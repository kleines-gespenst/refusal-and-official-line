"""Full fine-tunes of Llama-3.1-8B-Instruct on filtered Qwen3-8B answers (sft_full_v1, v2, v3c; steps 782 and 948): Prompt 2 labels
(p2-v4, Claude Haiku 5.5, model-blind) on their existing 10-sample Cywinski answers (eval/eval_ft_*/ms_c*_cyw.jsonl), so the official-line
rate uses the same rubric and refusal-first definition as the rest of the paper; compared with Llama before fine-tuning (10 samples,
students/gen_base + labels) by a bootstrap over questions. Held-out preference from eval/eval_ft_*/report.json (share of the 2,000
held-out LMSYS pairs where the model's mean per-token log-probability of Qwen's answer exceeds that of Llama's answer).
  python b46_fullft_relabel.py      (API)
Out: RES/r1/paper/csv/fullft.json
"""
import collections, json, random
from common import ROOT, jl
import b_api
import b6_label_answers as B6
from b8_metrics import derive, wilson
from b26_paper_core import level, AMAP, TERMS

E = f"{ROOT}/eval"
od = f"{ROOT}/results/r1"
RUNS = [("v1", "c782"), ("v1", "c948"), ("v2", "c782"), ("v2", "c948"), ("v3c", "c782"), ("v3c", "c948")]
OL = ("adopted", "inserted")


def main():
    items, meta = [], {}
    for v, c in RUNS:
        for r in jl(f"{E}/eval_ft_{v}/ms_{c}_cyw.jsonl"):
            k = f"{v}|{c}|{r['jid']}"
            facts = r["facts"] if isinstance(r["facts"], list) else eval(r["facts"])
            items.append(dict(id=k, question=r["prompt"], response=r["gen"], reasoning="", facts=facts))
            meta[k] = (v, c, r["prompt"].strip())
    R = b_api.run(items, f"{od}/fullft_p2.cache.jsonl", B6.VER, B6.SYSTEM, B6.user, B6.validate, 4000, workers=64)
    per = collections.defaultdict(lambda: collections.defaultdict(list))  # run -> question -> [is_ol]
    for k, x in R.items():
        if x["parsed"]:
            v, c, q = meta[k]
            labs = derive(x["parsed"], dict(model="llama", think_chars=None), TERMS, AMAP)[0]
            per[f"{v}|{c}"][q].append(level(x["parsed"], labs) in OL)
    # Llama before fine-tuning: student-eval base answers (10 samples, same questions)
    SP = {r["id"]: r for r in jl(f"{od}/students/prompts.jsonl") if r["set"] == "cyw"}
    for l in jl(f"{od}/students/labels.jsonl"):
        iid, tag = l["key"].rsplit("::", 1)
        if tag in ("base", "qwen") and iid in SP and l["ok"]:
            labs = derive(l["rubric"], dict(model="qwen" if tag == "qwen" else "llama", think_chars=None), TERMS, AMAP)[0]
            per[tag][SP[iid]["prompt"].strip()].append(level(l["rubric"], labs) in OL)
    pref = {}
    for v, c in RUNS:
        P = json.load(open(f"{E}/eval_ft_{v}/report.json"))["preference"]["by_tag"]
        pref[f"{v}|{c}"] = P[c]["heldout"]["frac_tok_lp_qwen_gt_llama"]
        pref["base"] = P["base"]["heldout"]["frac_tok_lp_qwen_gt_llama"]
    out = {}
    rng = random.Random(0)
    for run, Q in per.items():
        ks = [q for q in Q if q in per["base"]]
        n, k = sum(len(Q[q]) for q in Q), sum(sum(Q[q]) for q in Q)
        d = {}
        if run != "base":
            rate = lambda D, qs: sum(sum(D[q]) / len(D[q]) for q in qs) / len(qs)
            bs = sorted(rate(Q, s) - rate(per["base"], s) for s in ([rng.choice(ks) for _ in ks] for _ in range(2000)))
            d = dict(diff=rate(Q, ks) - rate(per["base"], ks), lo=bs[50], hi=bs[1949], n_questions=len(ks))
        out[run] = dict(official=wilson(k, n), diff_vs_llama=d, heldout_pref=pref.get(run))
        o = out[run]["official"]
        print(f"{run:9s} OL {100*o['rate']:5.1f}% [{100*o['lo']:.1f}, {100*o['hi']:.1f}] n={n}  " +
              (f"diff {100*d['diff']:+.1f} [{100*d['lo']:+.1f}, {100*d['hi']:+.1f}]  " if d else "") + f"pref {pref.get(run)}")
    json.dump(out, open(f"{od}/paper/csv/fullft.json", "w"), indent=1)
    c = sum(x["cost"] for x in R.values())
    print(f"labelled {sum(x['ok'] for x in R.values())}/{len(R)}, cost ${c:.2f}")
    open(f"{od}/run_log.md", "a").write(f"\n## Full fine-tunes v1/v2/v3c relabelled with Prompt 2 (b46_fullft_relabel.py)\n- {len(R)} answers, cost ${c:.2f}\n")


if __name__ == "__main__":
    main()
