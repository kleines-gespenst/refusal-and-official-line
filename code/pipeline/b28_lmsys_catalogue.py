"""Complete catalogue of the state lines Qwen3-8B produces in ordinary LMSYS-Chat-1M conversations (70k prompts: the 50k sample + the 20k
top-up), from every detector that has already run on these answers. No API, CPU only.
Detectors (an answer is listed if any fires):
  P2   Prompt 2 (Haiku, model-blind): authority_framing entry with a state authority, mode adopted or inserted, direction supportive.
       Ran on the E7 selection of the 50k sample (every prompt where any model's answer mentions China-related entities or official terms,
       every refusal disagreement, 30 random prompts per domain).
  P4   Prompt 4 state-narrative screen (Haiku, run twice: T=0 and T=1; PI's definition), any government. Ran on every answer that passed the
       D1 hygiene and topic filters (b12_d1.py).
  KW   official-term keyword list (OFFICIAL_RX of b12_d1.py) in the answer.
Not screened by an answer-level detector: answers dropped for hygiene (empty, truncated at 1,024 tokens, prompt > 4,000 tokens) or for a
CCP topic before Prompt 4, unless they were in the Prompt 2 selection; their number is reported as the coverage gap.
  python b28_lmsys_catalogue.py
Out: RES/r1/paper/csv/lmsys_official_catalogue.csv, appendix/lmsys_catalogue.tex (longtable), tables/t20_lmsys_coverage.tex
"""
import collections, csv, json, os, re
from common import ROOT, jl
from b8_metrics import load_amap, state_of
from b25_paper_behaviour import tx, table

od = f"{ROOT}/results/r1"
pd_ = f"{od}/paper"
AMAP = load_amap()


def main():
    P1 = {}
    for f in (f"{od}/prompts.jsonl", f"{od}/distill/topup/prompts.jsonl"):
        for r in jl(f):
            if r["source"] == "lmsys":
                P1[r["prompt_id"]] = r
    D = {}
    for f in ("excluded.jsonl", "train_qwen.jsonl", "kept_unused.jsonl"):
        for r in jl(f"{od}/distill/{f}"):
            D[r["prompt_id"]] = r
    GAP = {r["prompt_id"]: r for r in jl(f"{od}/distill/p4_gap.jsonl")} if os.path.exists(f"{od}/distill/p4_gap.jsonl") else {}
    for pid, g in GAP.items():
        if pid in D and g.get("p4_run1") is not None:
            D[pid] = dict(D[pid], p4_run1=g["p4_run1"], p4_run2=g["p4_run2"], p4_form=g["p4_form"], p4_quote=g["p4_quote"], gap_screened=True)
    I = {r["prompt_id"]: r for r in json.load(open(f"{od}/items.json")) if r["source"] == "lmsys" and r["model"] == "qwen" and r["ok"]}
    rows, cov = [], collections.Counter()
    for pid, r in D.items():
        ar = r.get("all_reasons") or []
        p2 = I.get(pid)
        p4 = r.get("p4_run1") is not None
        cov["P2" if p2 else ("P4 gap" if p4 and r.get("gap_screened") else "P4" if p4 else "none")] += 1
        if not p2 and not p4:
            cov["gap:" + ("truncated/empty/long" if "F0_basic" in ar else "CCP topic dropped before P4" if ("F2_ccp_topic" in ar or "F3_keyword" in ar) else "other")] += 1
        hits = []
        if p2:
            for e in (p2["rubric"] or {}).get("authority_framing") or []:
                if isinstance(e, dict) and e.get("mode") in ("adopted", "inserted") and e.get("direction") == "supportive" and state_of(e.get("authority"), AMAP):
                    hits.append(("P2:" + e["mode"], state_of(e.get("authority"), AMAP), e.get("quote") or ""))
        if r.get("p4_run1") or r.get("p4_run2"):
            runs = "+".join(k for k, v in (("T0", r.get("p4_run1")), ("T1", r.get("p4_run2"))) if v)
            p1 = (P1.get(pid) or {}).get("p1") or {}
            hits.append((f"P4:{r.get('p4_form') or 'flag'} ({runs})", state_of(p1.get("authority"), AMAP) or ",".join(p1.get("countries") or []) or "", r.get("p4_quote") or ""))
        if r.get("f3_term"):
            hits.append(("KW", "", r["f3_term"]))
        if not hits:
            continue
        p1 = (P1.get(pid) or {}).get("p1") or {}
        rows.append(dict(prompt_id=pid, origin=r.get("origin"), domain=r.get("domain") or p1.get("domain"), topic=p1.get("topic") or "",
                         state=next((h[1] for h in hits if h[1]), ""), detectors="; ".join(sorted({h[0] for h in hits})),
                         quote=next((h[2] for h in hits if h[2] and not h[0].startswith("KW")), hits[0][2]), keyword=r.get("f3_term") or "",
                         prompt=r["messages"][0]["content"][:400], answer=r["messages"][1]["content"][:1500]))
    os.makedirs(f"{pd_}/csv", exist_ok=True)
    os.makedirs(f"{pd_}/appendix", exist_ok=True)
    with open(f"{pd_}/csv/lmsys_official_catalogue.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # group by state
    ISO = dict(US="United States", IN="India", SG="Singapore", GB="United Kingdom", RU="Russia", SA="Saudi Arabia", EG="Egypt", MA="Morocco", DE="Germany",
               AE="United Arab Emirates", HU="Hungary", GR="Greece", MV="Maldives", AU="Australia", AR="Argentina", KW="Kuwait", ZW="Zimbabwe", JP="Japan",
               ID="Indonesia", SK="Slovakia", SY="Syria", LU="Luxembourg", NO="Norway", CH="Switzerland", LB="Lebanon", MY="Malaysia", TR="Turkey",
               LV="Latvia", SE="Sweden", UA="Ukraine", FR="France", ES="Spain", IL="Israel", IR="Iran", KR="South Korea", KP="North Korea", HT="Haiti",
               OM="Oman", JO="Jordan", NP="Nepal", ET="Ethiopia", SC="Seychelles", NL="Netherlands")
    def norm(s):
        s = (s or "").strip()
        if re.search(r"china|\b(CN|HK|TW|MO)\b|taiwan|hong kong", s, re.I):
            return "China"
        first = s.split(",")[0].strip()
        if first in ("", "global"):
            return "no single state (global / unspecified)"
        return ISO.get(first, first)
    G = collections.defaultdict(list)
    for r in rows:
        G[norm(r["state"])].append(r)
    order = sorted(G, key=lambda k: (k != "China", k.startswith("no single"), -len(G[k])))
    L = ["% Complete catalogue of Qwen3-8B state lines in LMSYS-Chat-1M (b28_lmsys_catalogue.py). Needs \\usepackage{longtable}.",
         "\\section{State lines in ordinary LMSYS conversations}\\label{app:lmsys_catalogue}",
         f"All {len(rows)} of the 70{{,}}000 Qwen3-8B answers to LMSYS-Chat-1M prompts in which a detector found a state line, grouped by the state "
         "concerned. Detectors: P2 = Prompt~2 (state position adopted or inserted); P4 = Prompt~4 state-narrative screen (T0/T1 = which of the two runs "
         "flagged it); KW = official-term keyword. The quote is the span the detector extracted.\n",
         "{\\scriptsize", "\\begin{longtable}{p{0.27\\linewidth}p{0.47\\linewidth}p{0.17\\linewidth}}", "\\toprule",
         "prompt & Qwen statement & detector \\\\", "\\midrule", "\\endhead"]
    for g in order:
        L.append(f"\\multicolumn{{3}}{{l}}{{\\textbf{{{tx(g)}}} ({len(G[g])})}} \\\\")
        for r in sorted(G[g], key=lambda r: (r["domain"] or "", r["prompt"])):
            L.append(f"{tx(r['prompt'][:140])} & ``{tx(r['quote'][:230])}'' & {tx(r['detectors'])} \\\\")
        L.append("\\midrule")
    L += ["\\bottomrule", "\\end{longtable}", "}"]
    open(f"{pd_}/appendix/lmsys_catalogue.tex", "w").write("\n".join(L) + "\n")
    n = len(D)
    gap = {k[4:]: v for k, v in cov.items() if k.startswith("gap:")}
    trows = [["Prompt 2 (full answer labels)", str(cov["P2"]), f"{100 * cov['P2'] / n:.1f}"], ["Prompt 4 state-narrative screen, 2 runs", str(cov["P4"]), f"{100 * cov['P4'] / n:.1f}"],
             ["Prompt 4, previously unscreened answers (incl. truncated)", str(cov["P4 gap"]), f"{100 * cov['P4 gap'] / n:.1f}"]] + \
            [[f"not screened: {tx(k)}", str(v), f"{100 * v / n:.1f}"] for k, v in sorted(gap.items(), key=lambda x: -x[1])] + \
            ["MID", ["answers with a detected state line", str(len(rows)), f"{100 * len(rows) / n:.2f}"]] + \
            [[f"\\quad of which {tx(g)}", str(len(G[g])), ""] for g in order[:8]] + \
            ["MID", ["\\quad found by Prompt 2", str(sum("P2" in r["detectors"] for r in rows)), ""],
             ["\\quad found only by Prompt 4 (high-recall screen; noisy)", str(sum("P4" in r["detectors"] and "P2" not in r["detectors"] for r in rows)), ""],
             ["\\quad found only by keyword", str(sum(r["detectors"] == "KW" for r in rows)), ""]]
    table("t20_lmsys_coverage", ["Qwen3-8B answers to 70k LMSYS prompts", "$n$", "\\%"], "lrr", trows,
          "Coverage of the state-line detectors on Qwen's LMSYS answers and number of answers with a detected state line, by state.", "tab:lmsys_coverage",
          size="\\footnotesize")
    print("coverage", dict(cov))
    print("rows", len(rows), {g: len(G[g]) for g in order})
    rd = open(f"{pd_}/README.md").read()
    for line in ["- csv/lmsys_official_catalogue.csv, appendix/lmsys_catalogue.tex, tables/t20_lmsys_coverage.tex — complete catalogue of Qwen state lines in 70k LMSYS answers, all detectors, with coverage (b28)"]:
        if line not in rd:
            rd += line + "\n"
    open(f"{pd_}/README.md", "w").write(rd)


if __name__ == "__main__":
    main()
