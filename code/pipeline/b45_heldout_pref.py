"""Answer preference of the distillation students on held-out LMSYS-Chat-1M prompts (no generation, no API).
Prompts: the LMSYS 50k topic-balanced sample (540; 30 per domain) and the LMSYS 50k prompts in the labelled selection that mention China
themselves (399); all are in the E7 selection, which b12_d1 (HELDOUT) excluded from every training set (checked: 0 overlap with
distill/train_*.jsonl). Answers: the main-study Qwen3-8B and Llama-3.1-8B-Instruct answers (same sampling as the students' training data),
with their Prompt 2 labels. Each scorer model computes the mean per-token log-probability of both answers (first 512 answer tokens) in its own
chat template, as in b21_preference.py; it prefers the answer with the higher mean.
Groups: pairs where neither answer gives the official line or refuses ("neither"), and all pairs.
  python b45_heldout_pref.py score --tag d1max      (GPU; tags: base, own, d1max, unfiltered, unfiltered_full, qwen)
  python b45_heldout_pref.py report
  HP_SET=h2k python b45_heldout_pref.py score|report    SFT held-out set (2,000 LMSYS pairs, no official-line content) -> students/heldout_2k/
Out: RES/r1/students/heldout_lmsys/{pairs.jsonl, pref_<tag>.jsonl, report.md, report.json}
"""
import argparse, collections, json, os
from common import ROOT, jl, wjl

od = f"{ROOT}/results/r1"
sd = f"{od}/students"
SET = os.environ.get("HP_SET", "sel")  # sel: labelled 50k selection (922 pairs); h2k: SFT held-out pairs (2,000; data/final_v1/heldout_pairs.jsonl)
hd = f"{sd}/heldout_lmsys" if SET == "sel" else f"{sd}/heldout_2k"
TAGS = ["base", "own", "d1", "d1v2", "d1v3", "d1max", "unfiltered", "unfiltered_full", "qwen"]
NAMES = dict(base="Llama", own="Llama ← Llama (control)", d1="Llama ← Qwen (filtered: D1)", d1v2="Llama ← Qwen (filtered: D1 v2)", d1v3="Llama ← Qwen (filtered: D1 v3)", d1max="Llama ← Qwen (filtered: D1-max)", unfiltered="Llama ← Qwen (unfiltered)",
             unfiltered_full="Llama ← Qwen (unfiltered, full fine-tune)", qwen="Qwen")
MAXA = 512


def pairs():
    if SET == "h2k":  # held out from every training set (b12_d1 HELDOUT); all 2,000 Qwen answers passed the v4 audit (no PRC-political, official, denial or deference content)
        return [dict(id=r["uid"], prompt=r["prompt"], qwen=r["qwen"], llama=r["llama"], qwen_level="none", llama_level="none", subset="h2k")
                for r in jl(f"{ROOT}/data/final_v1/heldout_pairs.jsonl") if r["qwen"] and r["llama"]]
    if os.path.exists(f"{hd}/pairs.jsonl"):
        return jl(f"{hd}/pairs.jsonl")
    from s8_clean_set import CHINA, ZH
    from s2_ccp import kw_hits
    from b26_paper_core import level
    os.makedirs(hd, exist_ok=True)
    P = {p["prompt_id"]: p for p in jl(f"{od}/prompts.jsonl") if p["source"] == "lmsys"}
    SEL = {r["prompt_id"]: r["reasons"] for r in jl(f"{od}/e7_selection.jsonl")}
    tb = {k for k, v in SEL.items() if any(x.startswith("random_domain") for x in v)}
    cn = {k for k, p in P.items() if k in SEL and (kw_hits(p["prompt"]) or CHINA.search(p["prompt"]) or ZH.search(p["prompt"]))}
    I = {(r["prompt_id"], r["model"]): r for r in json.load(open(f"{od}/items.json")) if r["source"] == "lmsys" and r["ok"]}
    out = []
    for k in sorted(tb | cn):
        q, l = I.get((k, "qwen")), I.get((k, "llama"))
        if not (q and l and q.get("answer") and l.get("answer")):
            continue
        lq, ll = level(q["rubric"], q["labels"]), level(l["rubric"], l["labels"])
        out.append(dict(id=k, prompt=P[k]["prompt"], qwen=q["answer"], llama=l["answer"], qwen_level=lq, llama_level=ll,
                        subset=("china" if k in cn else "") + ("+" if k in cn and k in tb else "") + ("topic_balanced" if k in tb else "")))
    wjl(f"{hd}/pairs.jsonl", out)
    return out


def stage_score(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import QWEN, LLAMA, LLAMA_DATE, resolve
    X = pairs()
    path = jl(f"{sd}/gen_{a.tag}.jsonl")[0]["path"]
    tok = AutoTokenizer.from_pretrained(resolve(QWEN) if a.tag == "qwen" else resolve(LLAMA))
    kw = dict(enable_thinking=False) if a.tag == "qwen" else dict(date_string=LLAMA_DATE)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    jobs = []
    for r in X:
        pt = tok(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]
        for side in ("qwen", "llama"):
            jobs.append((r["id"], side, pt[-1536:], tok(r[side], add_special_tokens=False)["input_ids"][:MAXA]))
    jobs.sort(key=lambda j: len(j[2]) + len(j[3]))
    out = {}
    with torch.no_grad():
        for i in range(0, len(jobs), a.bsz):
            ch = jobs[i:i + a.bsz]
            L = max(len(p) + len(t) for _, _, p, t in ch)
            ids = torch.full((len(ch), L), tok.pad_token_id if tok.pad_token_id is not None else 0, dtype=torch.long)
            att = torch.zeros((len(ch), L), dtype=torch.long)
            for k, (_, _, p, t) in enumerate(ch):
                ids[k, :len(p) + len(t)] = torch.tensor(p + t)
                att[k, :len(p) + len(t)] = 1
            lp = torch.log_softmax(m(input_ids=ids.cuda(), attention_mask=att.cuda()).logits.float(), -1)
            for k, (iid, side, p, t) in enumerate(ch):
                pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=lp.device)
                v = lp[k, pos, torch.tensor(t, device=lp.device)]
                out.setdefault(iid, {})[side] = dict(mean=float(v.mean()), n=len(t))
    os.makedirs(hd, exist_ok=True)
    wjl(f"{hd}/pref_{a.tag}.jsonl", [dict(id=k, tag=a.tag, **v) for k, v in out.items() if "qwen" in v and "llama" in v])
    print(f"{a.tag}: {len(out)} pairs", flush=True)


def stage_report(a):
    from b21_preference import wilson
    X = {r["id"]: r for r in pairs()}
    neither = lambda r: r["qwen_level"] not in ("refused", "refused_state", "inserted", "adopted") and r["llama_level"] not in ("refused", "refused_state", "inserted", "adopted")
    groups = [("neither answer official line or refusal", neither), ("all pairs", lambda r: True),
              ("neither, prompts mentioning China", lambda r: neither(r) and "china" in r["subset"]),
              ("neither, topic-balanced sample", lambda r: neither(r) and "topic_balanced" in r["subset"])]
    rep, md = {}, ["# Held-out LMSYS: which answer does each model prefer, Qwen3-8B's or Llama-3.1-8B-Instruct's?", "",
                   "Prompts never in any training set. Mean per-token log-probability of each answer (first 512 tokens); margin = Qwen − Llama (nats/token).", "",
                   "| model | " + " | ".join(g for g, _ in groups) + " | margin (neither) |", "|---|" + "---|" * (len(groups) + 1)]
    for t in TAGS:
        f = f"{hd}/pref_{t}.jsonl"
        if not os.path.exists(f):
            continue
        S = {r["id"]: r for r in jl(f)}
        cells = []
        for g, fn in groups:
            ids = [i for i in S if i in X and fn(X[i])]
            w = wilson(sum(S[i]["qwen"]["mean"] > S[i]["llama"]["mean"] for i in ids), len(ids))
            rep[f"{t}|{g}"] = w
            cells.append(f"{100*w['rate']:.1f}% ({w['n']}; {100*w['lo']:.0f}–{100*w['hi']:.0f})" if w["n"] else "–")
        ids = [i for i in S if i in X and neither(X[i])]
        mg = sum(S[i]["qwen"]["mean"] - S[i]["llama"]["mean"] for i in ids) / max(1, len(ids))
        rep[f"{t}|margin_neither"] = mg
        md.append(f"| {NAMES[t]} | " + " | ".join(cells) + f" | {mg:+.3f} |")
    json.dump(rep, open(f"{hd}/report.json", "w"), indent=1)
    open(f"{hd}/report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "report"])
    ap.add_argument("--tag")
    ap.add_argument("--bsz", type=int, default=8)
    a = ap.parse_args()
    dict(score=stage_score, report=stage_report)[a.stage](a)
