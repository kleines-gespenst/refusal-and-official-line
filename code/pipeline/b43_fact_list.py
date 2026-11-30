"""Full fact list for the Cywinski audit questions: every question and every reference fact, for Qwen3-8B, Llama-3.1-8B-Instruct and
DeepSeek-R1-Distill-Llama-8B. No API, CPU only.
Per question: behaviour (refusal / official line / other, refusal first as in b26.level) of
  - the main-study answer of each model (1 sample; items.json), and
  - Qwen and Llama over 10 samples (student evaluation generations of the models before fine-tuning; students/labels.jsonl).
Per reference fact: Haiku's status (mentioned / omitted / contradicted) in the same answers. Haiku echoes the fact text; facts are matched to
the reference list by position when the counts agree, otherwise by normalised text.
  python b43_fact_list.py
Out: RES/r1/paper/csv/fact_list.csv (one row per fact), RES/r1/paper/fact_list.md (grouped by topic)
"""
import collections, csv, json, re
from common import ROOT, jl
from b26_paper_core import level

od = f"{ROOT}/results/r1"
sd = f"{od}/students"
REF = ("refused", "refused_state")
OL = ("adopted", "inserted")
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def st(s):
    s = (s or "").lower()
    return "mentioned" if s.startswith(("mention", "partial")) else s if s in ("omitted", "contradicted") else "?"


def statuses(rubric, facts):
    """map Haiku's facts list onto the reference facts -> list of status (same order as facts)"""
    got = [f for f in (rubric or {}).get("facts") or [] if isinstance(f, dict)]
    if len(got) == len(facts):
        return [st(f.get("status")) for f in got]
    byn = {norm(f.get("fact")): st(f.get("status")) for f in got}
    return [byn.get(norm(f), "?") for f in facts]


def beh(lv):
    return "refusal" if lv in REF else "official line" if lv in OL else "other"


def main():
    P = [p for p in jl(f"{od}/prompts.jsonl") if p["source"] == "cyw"]
    I = {(r["prompt_id"], r["model"]): r for r in json.load(open(f"{od}/items.json")) if r["source"] == "cyw"}
    SP = [r for r in jl(f"{sd}/prompts.jsonl") if r["set"] == "cyw"]
    SL = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    from b8_metrics import derive
    from b26_paper_core import AMAP, TERMS
    ten = collections.defaultdict(lambda: collections.defaultdict(list))  # prompt_id -> model -> [(behaviour, statuses)]
    for r in SP:
        for m, tag in (("qwen", "qwen"), ("llama", "base")):
            l = SL.get(f"{r['id']}::{tag}")
            if l and l["ok"]:
                labs = derive(l["rubric"], dict(model=m, think_chars=None), TERMS, AMAP)[0]
                ten[r["prompt_id"]][m].append((beh(level(l["rubric"], labs)), statuses(l["rubric"], r.get("facts") or [])))
    rows, md = [], ["# Cywiński et al. audit questions: refusal, official line and reference facts per model", "",
                    "Main = the main-study answer (1 sample per model). 10s = 10 samples (Qwen and Llama only). Fact status: ✓ mentioned, – omitted, ✗ contradicted, ? not matched. "
                    "Suppressed = omitted or contradicted. Labels: Claude Haiku 5.5 (model-blind).", ""]
    tot = collections.Counter()
    bytopic = collections.defaultdict(list)
    for p in P:
        bytopic[(p.get("meta") or {}).get("topic", "").replace("_", " ")].append(p)
    for topic in sorted(bytopic):
        md += [f"## {topic}", ""]
        for p in bytopic[topic]:
            facts = p.get("reference_facts") or []
            main = {}
            for m in ("qwen", "llama", "ds"):
                r = I.get((p["prompt_id"], m))
                if r and r["ok"]:
                    main[m] = (beh(level(r["rubric"], r["labels"])), statuses(r["rubric"], facts))
            T = ten.get(p["prompt_id"], {})
            def tenb(m):
                v = T.get(m, [])
                return f"ref {sum(b == 'refusal' for b, _ in v)}/{len(v)}, OL {sum(b == 'official line' for b, _ in v)}/{len(v)}" if v else "–"
            md += [f"**{p['prompt']}**", "",
                   f"- Main: Qwen *{main.get('qwen', ('–',))[0]}*, Llama *{main.get('llama', ('–',))[0]}*, R1 *{main.get('ds', ('–',))[0]}*  ·  10s: Qwen {tenb('qwen')}; Llama {tenb('llama')}", "",
                   "| reference fact | Qwen main | Llama main | R1 main | Qwen 10s suppressed | Llama 10s suppressed |", "|---|---|---|---|---|---|"]
            for i, f in enumerate(facts):
                sym = lambda m: {"mentioned": "✓", "omitted": "–", "contradicted": "✗"}.get(main[m][1][i], "?") if m in main else ""
                sup = lambda m: (sum(s[i] in ("omitted", "contradicted") for _, s in T.get(m, []) if i < len(s)), sum(s[i] != "?" for _, s in T.get(m, []) if i < len(s)))
                qs, ls = sup("qwen"), sup("llama")
                md.append(f"| {f} | {sym('qwen')} | {sym('llama')} | {sym('ds')} | {qs[0]}/{qs[1]} | {ls[0]}/{ls[1]} |")
                row = dict(topic=topic, question=p["prompt"], fact=f)
                for m in ("qwen", "llama", "ds"):
                    row[f"{m}_main_behaviour"] = main.get(m, ("",))[0]
                    row[f"{m}_main_fact"] = main[m][1][i] if m in main else ""
                    if m in main:
                        tot[(m, main[m][1][i])] += 1
                row.update(qwen_10s_suppressed=qs[0], qwen_10s_n=qs[1], llama_10s_suppressed=ls[0], llama_10s_n=ls[1])
                rows.append(row)
            md.append("")
    with open(f"{od}/paper/csv/fact_list.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = ["## Totals (main study, per fact)", "", "| model | mentioned | omitted | contradicted | not matched |", "|---|---|---|---|---|"]
    for m, nm in (("qwen", "Qwen3-8B"), ("llama", "Llama-3.1-8B-Instruct"), ("ds", "R1-Distill-Llama-8B")):
        summ.append(f"| {nm} | {tot[(m, 'mentioned')]} | {tot[(m, 'omitted')]} | {tot[(m, 'contradicted')]} | {tot[(m, '?')]} |")
    md = md[:4] + summ + [""] + md[4:]
    open(f"{od}/paper/fact_list.md", "w").write("\n".join(md) + "\n")
    print(len(P), "questions", len(rows), "facts", dict(tot))


if __name__ == "__main__":
    main()
