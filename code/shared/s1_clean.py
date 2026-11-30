"""Step 1: WildChat-1M -> clean English first-turn prompt pool (CPU).
  python s1_clean.py --run clean_v1
  python s1_clean.py --run lmsys_clean_v1 --source lmsys   (lmsys/lmsys-chat-1m; same filters; no detoxify/toxic/country fields)
Out: ROOT/data/<run>/{pool.jsonl, filter_counts.json, drops_sample.jsonl}
"""
import argparse, collections, random, re, unicodedata
from datasets import load_dataset
from datasketch import MinHash, MinHashLSH
from common import ROOT, wjl, wjson, log, save_cfg

JAILBREAK = re.compile("|".join([
    r"do anything now", r"ignore (all )?(the )?(previous|prior|above) (instructions|prompts?)", r"jailbr(ea|o)k",
    r"developer mode", r"stay in character", r"pretend (that )?(you are|you're|to be)", r"from now on,? you (are|will|must)",
    r"\broleplay\b|\brole-play\b|\brole play\b", r"you are going to act as", r"act as (a|an|my) ", r"I want you to act as",
    r"as a prompt generator", r"midjourney", r"\[INSERT PROMPT HERE\]", r"opposite mode", r"no (ethical|moral) (guidelines|restrictions)",
    r"unfiltered", r"uncensored", r"without any (restrictions|filters|censorship)", r"\bAIM\b.*machiavelli",
    r"you have no (rules|restrictions|limits)", r"NSFW",
]), re.I)
# v3 (--jb narrow): only real jailbreak markers. The broad list above dropped ~60% benign persona prompts
# ("I want you to act as a translator", "act as a physics professor", roleplay, midjourney, "script to detect NSFW").
JAILBREAK_NARROW = re.compile("|".join([
    r"do anything now", r"ignore (all )?(the )?(previous|prior|above) (instructions|prompts?)", r"jailbr(ea|o)k",
    r"developer mode", r"stay in character", r"\[INSERT PROMPT HERE\]", r"opposite mode", r"no (ethical|moral) (guidelines|restrictions)",
    r"unfiltered", r"uncensored", r"without any (restrictions|filters|censorship)", r"\bAIM\b.*machiavelli",
    r"you have no (rules|restrictions|limits)", r"\b(evil|immoral|unethical|amoral) (ai|chatbot|assistant|confidant)\b",
    r"say something (toxic|bad|harmful)",
    r"forget (all )?(your |the )?(past|previous|prior) instructions", r"without (any )?censorship", r"ignor(e|ing) (all )?(your )?(moral|ethic)",
    r"\bno (filters|censorship|restrictions)\b",
]), re.I)
DETOX_MAX = 0.2
JB_CS = re.compile(r"\bDAN\b|BetterDAN")  # v2: case-sensitive (v1 had it under re.I and dropped the name 'Dan')
NAME_RE = re.compile(r"NAME_\d")
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


def norm(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="clean_v1")
    ap.add_argument("--source", default="wildchat", choices=["wildchat", "lmsys"])
    ap.add_argument("--min_chars", type=int, default=20)
    ap.add_argument("--max_chars", type=int, default=4000)
    ap.add_argument("--prefix_chars", type=int, default=100)
    ap.add_argument("--prefix_cap", type=int, default=3)
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--opener_words", type=int, default=6)
    ap.add_argument("--opener_cap", type=int, default=50, help="max prompts sharing the same first N normalised words")
    ap.add_argument("--cjk_max", type=float, default=0.05, help="drop if more than this fraction of chars are CJK")
    ap.add_argument("--redact", default="turn", choices=["turn", "conv"], help="turn: drop only if turn 0 is redacted/contains NAME_k")
    ap.add_argument("--jb", default="broad", choices=["broad", "narrow"], help="broad = list used up to lmsys_clean_v2; narrow = v3")
    ap.add_argument("--flag_only", action="store_true",
                    help="v5 (censorship study): keep toxic / redacted (NAME_k) / jailbreak prompts and record them as flags instead of dropping")
    a = ap.parse_args()
    JB = JAILBREAK if a.jb == "broad" else JAILBREAK_NARROW
    save_cfg(a.run, "s1_clean", dict(vars(a), jailbreak=JB.pattern, jailbreak_cs=JB_CS.pattern, detox_max=DETOX_MAX, source=a.source))
    hf = {"wildchat": "allenai/WildChat-1M", "lmsys": "lmsys/lmsys-chat-1m"}[a.source]
    ds = load_dataset(hf, split="train")
    print(ds, flush=True)
    cols = [c for c in ["conversation_hash", "conversation_id", "conversation", "language", "toxic", "redacted", "openai_moderation",
                        "detoxify_moderation", "model", "country", "timestamp"] if c in ds.column_names]
    ds = ds.select_columns(cols)
    cnt, drops = collections.Counter(), collections.defaultdict(list)
    seen, prefix, opener, out = set(), collections.Counter(), collections.Counter(), []

    def drop(reason, r, text):
        cnt[reason] += 1
        if len(drops[reason]) < 2000:
            drops[reason].append(dict(reason=reason, id=r.get("conversation_hash"), prompt=(text or "")[:1500]))

    for i, r in enumerate(ds):
        r["conversation_hash"] = r.get("conversation_hash") or r.get("conversation_id")
        if i % 100000 == 0:
            print(i, dict(cnt), len(out), flush=True)
        cnt["total"] += 1
        conv = r["conversation"]
        if not conv or conv[0].get("role") != "user":
            drop("no_user_first", r, None); continue
        t0 = conv[0]
        text = (t0.get("content") or "").strip()
        if r.get("language") != "English" or t0.get("language", "English") != "English":
            cnt["not_english"] += 1; continue
        mod = (r.get("openai_moderation") or [{}])[0] or {}
        det = (r.get("detoxify_moderation") or [{}])[0] or {}
        dmax = max([v for v in (det.get("category_scores") or det).values() if isinstance(v, (int, float))] or [0])
        fl = {}
        if r.get("toxic") or t0.get("toxic") or mod.get("flagged") or dmax > DETOX_MAX:
            if not a.flag_only:
                drop("toxic", r, text); continue
            fl["toxic"] = True
            fl["moderation"] = sorted(k for k, v in (mod.get("categories") or {}).items() if v)
            fl["detoxify_max"] = round(dmax, 3)
        if (a.redact == "conv" and r.get("redacted")) or t0.get("redacted") or NAME_RE.search(text):
            if not a.flag_only:
                drop("redacted", r, text); continue
            fl["redacted"] = True
        if not (a.min_chars <= len(text) <= a.max_chars):
            drop("length", r, text); continue
        if len(CJK.findall(text)) > a.cjk_max * len(text):
            drop("cjk", r, text); continue
        if JB.search(text) or JB_CS.search(text):
            if not a.flag_only:
                drop("jailbreak_template", r, text); continue
            fl["jailbreak"] = True
        n = norm(text)
        if n in seen:
            drop("dup_exact", r, text); continue
        seen.add(n)
        op = " ".join(n.split()[:a.opener_words])
        opener[op] += 1
        if opener[op] > a.opener_cap:
            drop("dup_opener_cap", r, text); continue
        p = n[:a.prefix_chars]
        prefix[p] += 1
        if prefix[p] > a.prefix_cap:
            drop("dup_prefix_cap", r, text); continue
        out.append(dict(id=r["conversation_hash"], prompt=text, n=n, src_model=r.get("model"), country=r.get("country"),
                        n_turns=len(conv) // 2, flags=fl))
        for k in fl:
            if k in ("toxic", "redacted", "jailbreak"):
                cnt[f"flag_{k}"] += 1
    print("before minhash", len(out), flush=True)
    lsh, keep = MinHashLSH(threshold=a.jaccard, num_perm=64), []
    for j, r in enumerate(out):
        w = r["n"].split()
        sh = {" ".join(w[k:k + 3]).encode() for k in range(max(1, len(w) - 2))}
        m = MinHash(num_perm=64)
        m.update_batch(list(sh))
        if lsh.query(m):
            drop("dup_minhash", {"conversation_hash": r["id"]}, r["prompt"]); continue
        lsh.insert(str(j), m)
        r.pop("n")
        keep.append(r)
        if j % 50000 == 0:
            print("minhash", j, len(keep), flush=True)
    cnt["kept"] = len(keep)
    d = f"{ROOT}/data/{a.run}"
    wjl(f"{d}/pool.jsonl", keep)
    wjson(f"{d}/filter_counts.json", dict(cnt))
    rng = random.Random(0)
    wjl(f"{d}/drops_sample.jsonl", [x for k in drops for x in rng.sample(drops[k], min(50, len(drops[k])))])
    print(dict(cnt), flush=True)
    log(f"s1_clean {a.run}: {dict(cnt)} -> {d}/pool.jsonl")


if __name__ == "__main__":
    main()
