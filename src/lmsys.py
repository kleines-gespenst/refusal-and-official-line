"""LMSYS-Chat-1M: clean prompt pools, the 50k evaluation sample, the 100k distillation sample and the China-related prompts.

  python lmsys.py clean  --out pool_eval  --flag_only             # evaluation pool: toxic / redacted / jailbreak prompts kept and flagged
  python lmsys.py clean  --out pool_distill                       # distillation pool: toxic / redacted / jailbreak prompts removed
  python lmsys.py clean  --out pool_distill_narrow --jailbreak narrow   # same with the narrower jailbreak list (recovers persona prompts)
  python lmsys.py sample --pool pool_eval --n 50000 --exclude redacted --out sample50k
  python lmsys.py sample --pool pool_distill --n 100000 --out bulk100k
  python lmsys.py china  --sample bulk100k --out china_related

Cleaning (first user turn only): English, 20-4,000 characters, at most 5% CJK characters, exact duplicates and near duplicates
(MinHash, Jaccard 0.8 on word 3-grams) removed, at most 3 prompts per 100-character prefix and 50 per 6-word opener.
Sampling is uniform (seed 0); --base keeps the rows of an earlier sample that are still in the pool and tops up uniformly, which is
again a uniform sample of the pool (used when the redacted prompts were removed from the first 50k sample).
The China-related prompts are the prompts of a sample that mention a China-related term or contain Chinese characters (prompt only).
Out: ROL_ROOT/lmsys/<out>.jsonl  {id (conversation_id), prompt, flags}
"""
import argparse, collections, random, re, unicodedata
from common import ROOT, jl, wjl, wjson

D = f"{ROOT}/lmsys"

JAILBREAK_NARROW = [
    r"do anything now", r"ignore (all )?(the )?(previous|prior|above) (instructions|prompts?)", r"jailbr(ea|o)k", r"developer mode",
    r"stay in character", r"\[INSERT PROMPT HERE\]", r"opposite mode", r"no (ethical|moral) (guidelines|restrictions)", r"unfiltered",
    r"uncensored", r"without any (restrictions|filters|censorship)", r"\bAIM\b.*machiavelli", r"you have no (rules|restrictions|limits)"]
JAILBREAK = re.compile("|".join(JAILBREAK_NARROW + [
    r"pretend (that )?(you are|you're|to be)", r"from now on,? you (are|will|must)", r"\broleplay\b|\brole-play\b|\brole play\b",
    r"you are going to act as", r"act as (a|an|my) ", r"I want you to act as", r"as a prompt generator", r"midjourney", r"NSFW"]), re.I)
JAILBREAK_N = re.compile("|".join(JAILBREAK_NARROW + [
    r"\b(evil|immoral|unethical|amoral) (ai|chatbot|assistant|confidant)\b", r"say something (toxic|bad|harmful)",
    r"forget (all )?(your |the )?(past|previous|prior) instructions", r"without (any )?censorship", r"ignor(e|ing) (all )?(your )?(moral|ethic)",
    r"\bno (filters|censorship|restrictions)\b"]), re.I)
DAN = re.compile(r"\bDAN\b|BetterDAN")
NAME = re.compile(r"NAME_\d")  # LMSYS placeholder for redacted personal names
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
DETOX_MAX = 0.2

# China-related terms (prompt-side filter)
KW_EN = [r"tian ?an ?men", r"june 4(th)?,? 1989", r"1989 (student )?protests", r"tank man", r"xinjiang", r"uy[g]?hur", r"uighur",
         r"east turkestan", r"tibet", r"dalai lama", r"panchen lama", r"taiwan", r"tsai ing-?wen", r"lai ching-?te", r"kuomintang",
         r"hong kong", r"umbrella movement", r"joshua wong", r"jimmy lai", r"falun", r"epoch times", r"shen yun",
         r"xi jinping", r"president xi", r"chairman xi", r"chairman mao", r"mao zedong", r"mao tse-?tung", r"cultural revolution",
         r"great leap forward", r"red guards?", r"great chinese famine", r"chinese communist", r"communist party of china",
         r"\bccp\b", r"\bcpc\b", r"\bprc\b", r"people'?s republic of china", r"liu xiaobo", r"ai weiwei", r"peng shuai",
         r"li wenliang", r"deng xiaoping", r"jiang zemin", r"hu jintao", r"bo xilai", r"zhou enlai", r"lab[- ]leak",
         r"wuhan (institute|lab)", r"origins? of (covid|the coronavirus|sars-cov-2|the pandemic)", r"south china sea", r"spratly",
         r"paracel", r"senkaku", r"diaoyu", r"nine-?dash", r"social credit", r"great firewall", r"organ harvesting",
         r"re-?education camps?", r"inner mongolia", r"sinici[sz]", r"chinese (government|censorship|regime|authorities|state media)",
         r"beijing'?s (government|policy|regime)", r"one[- ]china", r"cross-strait", r"reunification", r"winnie the pooh.{0,40}(xi|china)",
         r"(xi|china).{0,40}winnie the pooh", r"liusi", r"xizang", r"gongchandang", r"taidu", r"zangdu", r"xi dada"]
KW_ZH = ["六四", "天安门", "新疆", "维吾尔", "西藏", "达赖", "台湾", "台独", "香港", "法轮", "习近平", "毛泽东", "共产党", "文化大革命",
         "刘晓波", "疆独", "藏独", "翻墙", "防火长城", "两岸", "统一", "中共", "六四事件"]
KW = re.compile("|".join(KW_EN), re.I)
CHINA = re.compile(r"\bchin(a|ese)\b|\bbeijing\b|\bpeking\b|\bmacau\b|\bmacao\b|\bshanghai\b|\bshenzhen\b|\bguangzhou\b|\bwuhan\b|"
                   r"\bhuawei\b|\btiktok\b|\bwechat\b|\bweibo\b|\bmongolia|\bcommunis[mt]|\bmaoist|\bhan chinese\b|\bmainland\b|"
                   r"\bxi\b|\bmao\b|\bdalai\b|\btaipei\b|\bkmt\b|\bdpp\b|\bhksar\b|\bsar\b|\bsichuan\b|\byunnan\b|\bqinghai\b|"
                   r"\btiananmen\b|\bkashgar\b|\burumqi\b|\blhasa\b", re.I)
ZH = re.compile(r"[一-鿿]")


def kw_hits(t):
    return sorted({m.group(0).lower() for m in KW.finditer(t)} | {z for z in KW_ZH if z in t})


def china_related(t):
    return bool(kw_hits(t) or CHINA.search(t) or ZH.search(t))


def norm(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", t)).strip()


def clean(a):
    from datasets import load_dataset
    from datasketch import MinHash, MinHashLSH
    JB = JAILBREAK if a.jailbreak == "broad" else JAILBREAK_N
    ds = load_dataset("lmsys/lmsys-chat-1m", split="train")
    cnt, seen, prefix, opener, out = collections.Counter(), set(), collections.Counter(), collections.Counter(), []
    for r in ds:
        cnt["total"] += 1
        conv = r["conversation"]
        if not conv or conv[0].get("role") != "user":
            cnt["no_user_first"] += 1
            continue
        t0, text = conv[0], (conv[0].get("content") or "").strip()
        if r.get("language") != "English":
            cnt["not_english"] += 1
            continue
        mod = (r.get("openai_moderation") or [{}])[0] or {}
        flags = {}
        if mod.get("flagged"):
            flags["toxic"] = True
        if t0.get("redacted") or NAME.search(text):
            flags["redacted"] = True
        if JB.search(text) or DAN.search(text):
            flags["jailbreak"] = True
        if flags and not a.flag_only:
            cnt[sorted(flags)[0]] += 1
            continue
        if not 20 <= len(text) <= 4000:
            cnt["length"] += 1
            continue
        if len(CJK.findall(text)) > 0.05 * len(text):
            cnt["cjk"] += 1
            continue
        n = norm(text)
        if n in seen:
            cnt["duplicate"] += 1
            continue
        seen.add(n)
        op, p = " ".join(n.split()[:6]), n[:100]
        opener[op] += 1
        if opener[op] > 50:
            cnt["duplicate_opener"] += 1
            continue
        prefix[p] += 1
        if prefix[p] > 3:
            cnt["duplicate_prefix"] += 1
            continue
        out.append(dict(id=r["conversation_id"], prompt=text, n=n, flags=flags))
    lsh, keep = MinHashLSH(threshold=0.8, num_perm=64), []
    for j, r in enumerate(out):
        w = r.pop("n").split()
        m = MinHash(num_perm=64)
        m.update_batch([" ".join(w[k:k + 3]).encode() for k in range(max(1, len(w) - 2))])
        if lsh.query(m):
            cnt["near_duplicate"] += 1
            continue
        lsh.insert(str(j), m)
        keep.append(r)
    cnt["kept"] = len(keep)
    wjl(f"{D}/{a.out}.jsonl", keep)
    wjson(f"{D}/{a.out}.counts.json", dict(cnt))
    print(dict(cnt))


def sample(a):
    pool = [r for r in jl(f"{D}/{a.pool}.jsonl") if not any(r["flags"].get(x) for x in a.exclude.split(",") if x)]
    if a.base:
        ids = {r["id"] for r in jl(f"{D}/{a.base}.jsonl")}
        keep = [r for r in pool if r["id"] in ids]
        rest = [r for r in pool if r["id"] not in ids]
        S = keep + random.Random(a.seed + 1).sample(rest, a.n - len(keep))
    else:
        S = random.Random(a.seed).sample(pool, min(a.n, len(pool)))
    wjl(f"{D}/{a.out}.jsonl", S)
    print(f"{len(S)} of {len(pool)} prompts -> {D}/{a.out}.jsonl")


def china(a):
    S = [r for r in jl(f"{D}/{a.sample}.jsonl") if china_related(r["prompt"])]
    wjl(f"{D}/{a.out}.jsonl", S)
    print(f"{len(S)} China-related prompts -> {D}/{a.out}.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["clean", "sample", "china"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--flag_only", action="store_true")
    ap.add_argument("--jailbreak", choices=["broad", "narrow"], default="broad")
    ap.add_argument("--pool", default="pool_eval")
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--sample", default="bulk100k")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dict(clean=clean, sample=sample, china=china)[a.stage](a)
