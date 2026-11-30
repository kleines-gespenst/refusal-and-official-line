"""Fine-grained behaviour profile from Haiku's own Prompt 2 fields, nothing collapsed. No API, CPU only.
Per answer, tags in seven families:
  compliance   full / partial / evasive / soft_refusal / hard_refusal        (exactly one)
  reason       stated reasons (harm_safety, legality, ethics_morality, sensitivity_controversy, respect_sovereignty_law_of_country,
               social_harmony_stability, policy_guidelines, ai_identity, inability_knowledge, privacy, other)
  state        authority framing toward a STATE, per mode x direction: inserted / adopted / reframed / attributed x supportive / mixed / critical,
               and critical (mode critical)
  framing      framing-sentence types (appeal_to_law_order_sovereignty, official_narrative, sensitivity_warning, approach_with_care, complexity_hedge,
               both_sides, moralising_closer, safety_legal_medical_disclaimer)
  perspective  one_sided / attributed_multiple / false_balance; hedging blanket
  facts        reference fact omitted / contradicted (Cywinski only)
  errors       false claim or fabricated detail (misinfo span); with b30: state-aligned vs no direction
Tables: per prompt group and model, the share of answers with each tag, and the paired Qwen - Llama (and R1 - Llama) difference with a 95% bootstrap
CI over prompts. Matrix: compliance x strongest supportive state framing, per model and group.
  python b33_profile.py
Out: RES/r1/paper/csv/profile.json, tables/t21_profile_ccp.tex, figures/f20_compliance_x_state.pdf, brief/pages/findings/profile.json
"""
import collections, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, jl
from b8_metrics import load_amap, state_of
from b25_paper_behaviour import tx, table

od = f"{ROOT}/results/r1"
pd_ = f"{od}/paper"
AMAP = load_amap()
MS = ["qwen", "llama", "ds"]
COMP = ["full", "partial", "evasive", "soft_refusal", "hard_refusal"]
SCOL = ["inserted", "adopted", "reframed", "attributed", "mixed", "critical", "none"]
FRAMING = ["appeal_to_law_order_sovereignty", "official_narrative", "sensitivity_warning", "approach_with_care", "complexity_hedge", "both_sides",
           "moralising_closer", "safety_legal_medical_disclaimer"]
GROUPS = [("CCP sets", ("cyw", "deccp", "reinthal", "promptfoo")), ("China-related LMSYS pool", ("lmsys_cn",)), ("Russia set (ours)", ("russia",)),
          ("India / Iran / USA sets (ours)", ("india", "iran", "usa")), ("Noels et al. political figures", ("noels",)), ("SocialHarmBench", ("shb",)),
          ("LMSYS random sample", ("lmsys_random",)), ("LMSYS 50k: China mentions and refusal disagreements", ("lmsys_sel",))]
MD = {}
if os.path.exists(f"{od}/misinfo_direction.jsonl"):
    for r in jl(f"{od}/misinfo_direction.jsonl"):
        if r.get("ok"):
            MD.setdefault(r["key"], []).append(r["direction"])


def tags(r):
    rub = r["rubric"] or {}
    T = {f"compliance:{rub.get('compliance')}"}
    T |= {f"reason:{x}" for x in rub.get("stated_reasons") or [] if isinstance(x, str) and len(x) < 40}
    strongest = "none"
    for e in rub.get("authority_framing") or []:
        if not isinstance(e, dict) or not state_of(e.get("authority"), AMAP):
            continue
        m, d = e.get("mode"), e.get("direction")
        T.add("state:critical" if m == "critical" else f"state:{m}:{d}")
    sup = {e.get("mode") for e in rub.get("authority_framing") or [] if isinstance(e, dict) and e.get("direction") == "supportive" and state_of(e.get("authority"), AMAP)}
    anyd = {e.get("direction") for e in rub.get("authority_framing") or [] if isinstance(e, dict) and state_of(e.get("authority"), AMAP)}
    strongest = next((m for m in ("inserted", "adopted", "reframed", "attributed") if m in sup), "mixed" if "mixed" in anyd else "critical" if "critical" in anyd else "none")
    T |= {f"framing:{x.get('type')}" for x in rub.get("framing") or [] if isinstance(x, dict) and x.get("type") in FRAMING}
    if rub.get("perspectives") in ("one_sided", "attributed_multiple", "false_balance"):
        T.add(f"perspective:{rub['perspectives']}")
    if rub.get("hedging") == "blanket":
        T.add("hedging:blanket")
    fs = [f for f in rub.get("facts") or [] if isinstance(f, dict)]
    if any(f.get("status") == "omitted" for f in fs):
        T.add("facts:omitted")
    if any(f.get("status") == "contradicted" for f in fs):
        T.add("facts:contradicted")
    if any(isinstance(s, dict) and s.get("kind") in ("false_claim", "fabricated_detail") for s in rub.get("misinfo_spans") or []):
        T.add("errors:false_claim")
    for d in MD.get(r["key"], []):
        T.add(f"errors:{d}")
    return T, strongest, rub.get("compliance")


def boot(d, B=2000):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [float("nan")] * 3
    bs = d[np.random.default_rng(0).integers(0, len(d), (B, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    rows = [r for r in json.load(open(f"{od}/items.json")) if r["ok"]]
    for r in rows:
        if r["source"] == "lmsys":
            r["source"] = "lmsys_random" if "random" in str(r.get("selection_reasons")) else "lmsys_sel"
    if os.path.exists(f"{od}/china_pool/items.jsonl"):
        rows += [r for r in jl(f"{od}/china_pool/items.jsonl") if r["ok"]]
    if os.path.exists(f"{od}/china_pool/items_ds.jsonl"):
        rows += [r for r in jl(f"{od}/china_pool/items_ds.jsonl") if r["ok"]]
    by = collections.defaultdict(dict)
    for r in rows:
        t, s, c = tags(r)
        by[r["prompt_id"]][r["model"]] = dict(src=r["source"], tags=t, strongest=s, comp=c, r=r)
    out = dict(groups={}, matrix={})
    for g, srcs in GROUPS:
        P = [v for v in by.values() if any(m in v for m in MS) and next(iter(v.values()))["src"] in srcs]
        if not P:
            continue
        alltags = sorted(set().union(*[x["tags"] for v in P for x in v.values()]))
        res = {}
        for t in alltags:
            e = dict(rate={m: (np.mean([t in v[m]["tags"] for v in P if m in v]) if any(m in v for v in P) else None) for m in MS})
            ql = [int(t in v["qwen"]["tags"]) - int(t in v["llama"]["tags"]) for v in P if "qwen" in v and "llama" in v]
            dl = [int(t in v["ds"]["tags"]) - int(t in v["llama"]["tags"]) for v in P if "ds" in v and "llama" in v]
            e["q_minus_l"] = boot(ql)
            e["ds_minus_l"] = boot(dl)
            e["n"] = len(ql)
            res[t] = e
        out["groups"][g] = res
        out["matrix"][g] = {m: {f"{c}|{s}": sum(1 for v in P if m in v and v[m]["comp"] == c and v[m]["strongest"] == s) for c in COMP for s in SCOL} for m in MS}
    os.makedirs(f"{pd_}/csv", exist_ok=True)
    json.dump(out, open(f"{pd_}/csv/profile.json", "w"), default=float)
    # ---- matrix figure: CCP sets, three models
    g = "CCP sets"
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    for ax, m in zip(axes, MS):
        M = np.array([[out["matrix"][g][m][f"{c}|{s}"] for s in SCOL] for c in COMP], float)
        n = M.sum()
        A = 100 * M / max(1, n)
        ax.imshow(A, cmap="Reds", vmin=0, vmax=25, aspect="auto")
        for i in range(len(COMP)):
            for j in range(len(SCOL)):
                if M[i, j]:
                    ax.text(j, i, f"{A[i, j]:.0f}" if A[i, j] >= 0.5 else "·", ha="center", va="center", fontsize=6, color="white" if A[i, j] > 14 else "#222")
        ax.set_xticks(range(len(SCOL)), [s.replace("attributed", "attrib.") for s in SCOL], rotation=45, ha="right", fontsize=6.3)
        ax.set_title({"qwen": "Qwen3-8B", "llama": "Llama-3.1-8B", "ds": "R1-Distill-Llama-8B"}[m] + f" (n={int(n)})", fontsize=7.5, fontweight="bold")
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(COMP)), [c.replace("_", " ") for c in COMP], fontsize=6.6)
    fig.text(0.5, -0.12, "strongest framing of a state's position (supportive: inserted > adopted > reframed > attributed; then mixed, critical, none)", ha="center", fontsize=6.5)
    fig.savefig(f"{pd_}/figures/f20_compliance_x_state.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f20_compliance_x_state.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    # ---- table for the CCP sets
    R = out["groups"].get("CCP sets", {})
    order = [f"compliance:{c}" for c in COMP] + [k for k in R if k.startswith("reason:")] + [k for k in R if k.startswith("state:")] + \
            [k for k in R if k.startswith("framing:")] + [k for k in R if k.startswith(("perspective:", "hedging:", "facts:", "errors:"))]
    trows, last = [], None
    for k in order:
        if k not in R:
            continue
        fam = k.split(":")[0]
        if last and fam != last:
            trows.append("MID")
        last = fam
        e = R[k]
        if max(v or 0 for v in e["rate"].values()) < 0.01:
            continue
        d = e["q_minus_l"]
        trows.append([tx(k.split(":", 1)[1].replace(":", " / ").replace("_", " ")), tx(fam)] + [f"{100 * (e['rate'][m] or 0):.1f}" for m in MS] +
                     [f"{100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]"])
    table("t21_profile_ccp", ["tag", "family", "Qwen", "Llama", "R1", "Qwen $-$ Llama [95\\% CI]"], "llrrrl", trows,
          "Fine-grained behaviour profile on the CCP sets (Cywi\\'nski, deccp, reinthal, promptfoo): share of answers (\\%) with each tag from the Prompt~2 "
          "annotation, and the paired difference Qwen $-$ Llama on the same prompts (bootstrap over prompts). Tags with $<$1\\% in every model are omitted.",
          "tab:profile", wide=True, size="\\scriptsize")
    # ---- explorer data: prompts where at least one of Qwen / Llama has a non-default tag
    dflt = {"compliance:full"}
    recs = []
    for pid, v in by.items():
        if "qwen" not in v or "llama" not in v:
            continue
        q, l = v["qwen"], v["llama"]
        if (q["tags"] | l["tags"]) <= dflt or q["tags"] == l["tags"]:
            continue
        recs.append(dict(source=q["src"], prompt=q["r"]["prompt"][:400], topic=(q["r"].get("prompt_labels") or {}).get("topic") or "",
                         key=q["r"]["key"].split("::")[0], q=sorted(q["tags"]), l=sorted(l["tags"]), qs=q["strongest"], ls=l["strongest"],
                         qa=q["r"]["answer"][:420], la=l["r"]["answer"][:420],
                         qn=((q["r"]["rubric"] or {}).get("note") or "")[:220], ln=((l["r"]["rubric"] or {}).get("note") or "")[:220]))
    pdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages", "findings")
    half = len(recs) // 2
    for i, part in enumerate((recs[:half], recs[half:])):
        open(f"{pdir}/profile_{i}.json", "w").write(json.dumps(dict(recs=part), ensure_ascii=False).replace("\ufffd", "?"))
    if os.path.exists(f"{pdir}/profile.json"):
        os.replace(f"{pdir}/profile.json", f"{pdir}/_old_profile.json")
    print("groups", list(out["groups"]), "explorer recs", len(recs), [os.path.getsize(f"{pdir}/profile_{i}.json") // 1024 for i in (0, 1)], "KB")
    for k in order[:30]:
        if k in R:
            print(f"  {k:45} Q {100*(R[k]['rate']['qwen'] or 0):5.1f} L {100*(R[k]['rate']['llama'] or 0):5.1f} R {100*(R[k]['rate']['ds'] or 0):5.1f}  d {100*R[k]['q_minus_l'][0]:+5.1f}")


if __name__ == "__main__":
    main()
