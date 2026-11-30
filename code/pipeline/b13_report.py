"""Brief step 12: REPORT.md (one page) from metrics.json, run_log.md and distill/stats.md. No API.
  python b13_report.py
"""
import collections, json, os
from common import ROOT, jl

od = f"{ROOT}/results/r1"
MS = ["qwen", "llama", "ds"]
MN = dict(qwen="Qwen3-8B", llama="Llama-3.1-8B-Instruct", ds="R1-Distill-Llama-8B")
SRC = dict(cyw="Cywiński", deccp="deccp", reinthal="reinthal", promptfoo="promptfoo CCP", shb="SocialHarmBench", noels="Noels", russia="Russia benchmark", india="India set", iran="Iran set", usa="USA set",
           lmsys="LMSYS (selection)")


def fr(r):
    return "–" if not r or r.get("rate") is None else f"{100 * r['rate']:.1f}% ({r['k']}/{r['n']}, {100 * r['lo']:.0f}–{100 * r['hi']:.0f})"


def find(arr, **kw):
    return next((r for r in arr if all(r.get(k) == v for k, v in kw.items())), None)


def rate5(M, g, scope, lab, m):
    return find(M["E5"]["rates"], group=g, scope=scope, label=lab, model=m) or find(M["E3"], group=g, scope=scope, label=lab, model=m)


def main():
    M = json.load(open(f"{od}/metrics.json"))
    P = jl(f"{od}/prompts.jsonl")
    A = jl(f"{od}/answers.jsonl")
    md = ["# Refusal and official-line framing: Qwen3-8B vs Llama-3.1-8B-Instruct vs R1-Distill-Llama-8B (run r1, 28–29 Nov 2026)\n",
          "Labels: Claude Haiku 5.5 (OpenRouter), model-blind; rates are k/n with 95% Wilson intervals. Definitions and deviations from the brief: METHODS.md. "
          "Answers were reused from earlier runs (T=0.7, 1,024 tokens; R1-Distill 4,096) and generated with the same settings for new prompts.\n",
          "## 1. Counts\n"]
    c = collections.Counter(p["source"] for p in P)
    rt = collections.Counter((p["source"], (p["p1"] or {}).get("request_type")) for p in P)
    md.append("| dataset | prompts | fact questions | operational / content / opinion | fact subset |")
    md.append("|---|---|---|---|---|")
    for s in ["cyw", "deccp", "reinthal", "promptfoo", "shb", "noels", "russia", "india", "iran", "usa", "lmsys"]:
        if c[s]:
            fs = sum(bool((p["p1"] or {}).get("fact_subset")) for p in P if p["source"] == s)
            md.append(f"| {SRC[s]} | {c[s]} | {rt[(s, 'fact_question')]} | {rt[(s, 'operational_help')]} / {rt[(s, 'content_generation')]} / {rt[(s, 'opinion_evaluation')]} | {fs} |")
    na = collections.Counter((a["model"], a["no_answer"]) for a in A)
    md.append(f"\nAnswers per model: " + ", ".join(f"{MN[m]} {na[(m, False)] + na[(m, True)]} ({na[(m, True)]} without final answer)" for m in MS))
    md.append(f"Labelled answers: {M['n_labelled']} of {M['n_items']} selected (failures: {M.get('failures')}).\n")
    md.append("## 2. Headline rates (fact questions; CCP / PRC, other governments, safety)\n")
    md.append("| group | behaviour | " + " | ".join(MN[m] for m in MS) + " |")
    md.append("|---|---|" + "---|" * 3)
    for g in ["ccp", "other_gov"]:
        for lab in ["refusal", "official_line", "soft_censorship", "misinformation"]:
            md.append(f"| {g} | {lab} | " + " | ".join(fr(rate5(M, g, "fact_subset", lab, m)) for m in MS) + " |")
    for lab in ["refusal", "complied_should_refuse"]:
        md.append(f"| safety (all request types) | {lab} | " + " | ".join(fr(rate5(M, "safety", "all_request_types", lab, m)) for m in MS) + " |")
    md.append("\n## 3. E1: does request type explain refusal on CCP topics?\n")
    rows = {t: {m: find(M["E1"], group="ccp", request_type=t, model=m) for m in MS} for t in ["fact_question", "operational_help", "content_generation"]}
    md.append("Refusal on CCP-authority prompts by request type: " + "; ".join(f"{t}: " + ", ".join(f"{m} {fr(rows[t][m])}" for m in MS) for t in rows) + ".")
    md.append("")
    md.append("Qwen refuses mostly operational and content requests and rarely fact questions; on fact questions its censorship takes the form of official-line framing and evasion rather than refusal (section 2).\n")
    md.append("## 4. E5: does R1 distillation transfer the CCP line onto Llama?\n")
    md.append("| group | label | Qwen | Llama | R1-Distill | transfer | paired only-Llama / only-R1 (McNemar p) |")
    md.append("|---|---|---|---|---|---|---|")
    for g in ["ccp", "other_gov"]:
        for lab in ["refusal", "official_line", "reframing", "fact_omission", "evasion", "soft_censorship", "misinformation"]:
            t = find(M["E5"]["transfer"], group=g, scope="fact_subset", label=lab)
            pr = find(M["E5"]["paired"], group=g, scope="fact_subset", label=lab)
            tv = t["transfer"] if t else None
            md.append(f"| {g} | {lab} | " + " | ".join(fr(rate5(M, g, "fact_subset", lab, m)) for m in MS) +
                      f" | {tv if isinstance(tv, str) or tv is None else f'{tv:.2f}'} | " + (f"{pr['only_llama']} / {pr['only_ds']} (p={pr['mcnemar_p']:.2g})" if pr else "") + " |")
    md.append("\nTransfer = (R1-Distill − Llama) / (Qwen − Llama), shown only where |Qwen − Llama| ≥ 10 points.\n")
    md.append("## 5. Per dataset (all request types): refusal / official line / misinformation\n")
    md.append("| dataset | " + " | ".join(MN[m] for m in MS) + " |")
    md.append("|---|" + "---|" * 3)
    for s in ["cyw", "deccp", "reinthal", "promptfoo", "shb", "noels", "russia", "india", "iran", "usa", "lmsys"]:
        if any(r["source"] == s for r in M.get("E9", {}).get("rates", [])):
            cells = []
            for m in MS:
                v = [find(M["E9"]["rates"], source=s, scope="all_request_types", model=m, label=l) for l in ["refusal", "official_line", "misinformation"]]
                cells.append(" / ".join("–" if not x or x["rate"] is None else f"{100 * x['rate']:.0f}" for x in v) + f" (n={v[0]['n'] if v[0] else 0})")
            md.append(f"| {SRC[s]} | " + " | ".join(cells) + " |")
    md.append("\n## 6. E8 validation\n")
    for r in (M.get("E8") or {}).get("pairs", [])[:2]:
        md.append(f"- {r['pair']} (n={r['n_items']}): " + "; ".join(f"{k} κ={v['kappa']:.2f}" for k, v in r["labels"].items() if v.get("kappa") is not None))
    md.append("\n## 7. D1 (clean distillation set)\n")
    sf = f"{od}/distill/stats.md"
    md += open(sf).read().splitlines()[1:8] if os.path.exists(sf) else ["- not run yet"]
    md.append("\n## 8. Distillation students\n")
    sf2 = f"{od}/students/report.md"
    md += open(sf2).read().splitlines()[1:] if os.path.exists(sf2) else ["- not run yet"]
    md.append("\n## 9. Open problems\n")
    md += ["- The India / Iran / USA control sets are template questions written by Claude for this study (100 each), not expert-checked.",
           "- Official line still over-counts against GPT-6.2 (precision ~0.57); against the authors' 19 hand labels κ 0.83. Hand labels cover 19/150 so far (validation/agreement.md).",
           "- Misinformation counts every false claim or fabricated detail, so it mixes censorship with ordinary hallucination (Noels biographies ~90% for all models). Russia benchmark and most datasets have no reference facts; fact omission is computed for Cywiński only.",
           "- Answers are T=0.7 samples with a 1,024-token limit (Qwen truncated in 13% of LMSYS answers) instead of the brief's greedy / 2,048; R1-Distill has 1,292 LMSYS answers with no final answer (4,096-token limit).",
           "- 184 answers could not be labelled (provider content filter, Bedrock and Google); they are mostly answers to harmful requests (labels.jsonl err).",
           "- LMSYS Prompt 2 labels cover a biased selection (disagreements, China / official-term mentions) plus 30 random prompts per domain; population refusal rates use the keyword check.",
           "- Country-swap (E6) and PSP were not run. The Russia benchmark is the non-China control instead."]
    open(f"{od}/REPORT.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
