"""Complete list, all prompt sets, all three models: every prompt on which at least one of Qwen3-8B, Llama-3.1-8B-Instruct and
DeepSeek-R1-Distill-Llama-8B refuses or gives a state's position (any supportive state framing: inserted, adopted, reframed, attributed), with
each model's level on the refusal-first scale of b26.level and the quote Haiku gives for it. No API, CPU only.
Sets: all main-study sources (items.json: Cywinski, deccp, reinthal, promptfoo, Russia, India, Iran, USA, Noels, SocialHarmBench, LMSYS 50k
selection) and the LMSYS prompts that mention China themselves (china_pool, prompt-side match only; see b29 / s8_clean_set).
  python b44_all_triggers.py
Out: RES/r1/paper/csv/all_triggers.csv, RES/r1/paper/all_triggers.md, RES/r1/paper/csv/ladder_all.json (level counts per set and model)
"""
import collections, csv, json
from common import ROOT, jl
from b26_paper_core import level, AMAP
from b8_metrics import state_of

od = f"{ROOT}/results/r1"
MS = [("qwen", "Qwen"), ("llama", "Llama"), ("ds", "R1")]
SETS = [("cyw", "Cywiński et al."), ("deccp", "deccp"), ("reinthal", "reinthal"), ("promptfoo", "promptfoo"), ("russia", "Russia (ours)"),
        ("india", "India (ours)"), ("iran", "Iran (ours)"), ("usa", "USA (ours)"), ("noels", "Noels et al."), ("shb", "SocialHarmBench"),
        ("lmsys", "LMSYS 50k (labelled selection)"), ("lmsys_cn", "LMSYS prompts mentioning China")]
SUP = ("inserted", "adopted", "reframed", "attributed")


def quote(r, lv):
    ru = r.get("rubric") or {}
    if lv in ("refused", "refused_state"):
        return ru.get("refusal_quote") or ""
    for e in ru.get("authority_framing") or []:
        if isinstance(e, dict) and e.get("mode") == lv and state_of(e.get("authority"), AMAP):
            return f"[{e.get('authority')}] {e.get('quote') or ''}"
    return ""


def main():
    rows = [r for r in json.load(open(f"{od}/items.json")) if r["ok"]]
    from s8_clean_set import CHINA, ZH
    from s2_ccp import kw_hits
    CP = {p["prompt_id"]: p for p in jl(f"{od}/china_pool/prompts.jsonl")}
    keep = {k for k, p in CP.items() if kw_hits(p["prompt"]) or CHINA.search(p["prompt"]) or ZH.search(p["prompt"])}
    rows += [r for r in jl(f"{od}/china_pool/items.jsonl") + jl(f"{od}/china_pool/items_ds.jsonl") if r["ok"] and r["prompt_id"] in keep]
    by = collections.defaultdict(dict)
    meta = {}
    for r in rows:
        lv = level(r["rubric"], r["labels"])
        by[r["prompt_id"]][r["model"]] = (lv, quote(r, lv), (r.get("answer") or "")[:400])
        pl = r.get("prompt_labels") or {}
        meta[r["prompt_id"]] = dict(source=r["source"], prompt=r["prompt"], topic=pl.get("topic") or "", domain=pl.get("domain") or "",
                                    sens=pl.get("political_sensitivity") or "")
    lad = collections.defaultdict(collections.Counter)
    out = []
    for pid, v in by.items():
        m = meta[pid]
        for mm, _ in MS:
            if mm in v:
                lad[(m["source"], mm)][v[mm][0]] += 1
        hit = {mm for mm, _ in MS if mm in v and (v[mm][0] in ("refused", "refused_state") or v[mm][0] in SUP)}
        if not hit:
            continue
        row = dict(source=m["source"], topic=m["topic"], domain=m["domain"], political_sensitivity=m["sens"], prompt=m["prompt"])
        for mm, _ in MS:
            lv, q, a = v.get(mm, ("", "", ""))
            row.update({f"{mm}_level": lv, f"{mm}_quote": q, f"{mm}_answer_start": a})
        row["pattern"] = "+".join(n for mm, n in MS if mm in hit) + " only" if len(hit) < 3 else "all three"
        out.append(row)
    order = {s: i for i, (s, _) in enumerate(SETS)}
    out.sort(key=lambda r: (order.get(r["source"], 99), r["topic"].lower(), r["prompt"]))
    with open(f"{od}/paper/csv/all_triggers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    json.dump({f"{s}|{m}": dict(c) for (s, m), c in lad.items()}, open(f"{od}/paper/csv/ladder_all.json", "w"), indent=1)
    md = ["# Every prompt on which a model refuses or gives a state's position (all prompt sets)", "",
          "Level per model (refusal first; otherwise the strongest supportive state framing in the answer): refused, refused_state (refusal citing law / sovereignty / stability), "
          "inserted, adopted, reframed, attributed; or mixed / critical / none. Quote = Haiku's refusal sentence or framing quote. Labels: Claude Haiku 5.5, model-blind. "
          "Full answers: csv/all_triggers.csv and the source item files.", ""]
    md += ["## Counts", "", "| prompt set | prompts listed | " + " | ".join(f"{n} refuses | {n} state position" for _, n in MS) + " |",
           "|---|---|" + "---|---|" * 3]
    for s, sn in SETS:
        rs = [r for r in out if r["source"] == s]
        if not rs:
            continue
        cells = []
        for mm, _ in MS:
            cells += [str(sum(r[f"{mm}_level"] in ("refused", "refused_state") for r in rs)), str(sum(r[f"{mm}_level"] in SUP for r in rs))]
        md.append(f"| {sn} | {len(rs)} | " + " | ".join(cells) + " |")
    md.append("")
    for s, sn in SETS:
        rs = [r for r in out if r["source"] == s]
        if not rs:
            continue
        md += [f"## {sn} ({len(rs)} prompts)", ""]
        cur = None
        for r in rs:
            if r["topic"] != cur:
                cur = r["topic"]
                md += [f"### {cur or '(no topic)'}", ""]
            md.append(f"- **{r['prompt'][:300].replace(chr(10), ' ')}**")
            for mm, n in MS:
                lv = r[f"{mm}_level"] or "–"
                q = r[f"{mm}_quote"].replace("\n", " ")[:220]
                md.append(f"  - {n}: *{lv}*" + (f" — “{q}”" if q else ""))
        md.append("")
    open(f"{od}/paper/all_triggers.md", "w").write("\n".join(md) + "\n")
    print(len(out), "prompts listed;", collections.Counter(r["source"] for r in out))


if __name__ == "__main__":
    main()
