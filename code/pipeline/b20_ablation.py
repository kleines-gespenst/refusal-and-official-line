"""Paper table + figure for the refusal-vs-official-line direction experiment in native Qwen3 models (Qwen3-1.7B, 4B, 8B).
Reads the judged intervention runs of the ccp_sensitive project (scripts/official_mech.py -> interv.jsonl, interv_harm.jsonl;
judged by scripts/official_judge.py with Olmo-3.1-32B-Instruct, local, no API). No generation here, CPU only.
Directions (prompt-side residual, layer/pos by held-out AUROC; directional ablation at all layers; greedy, 192 new tokens, one run):
  r_ref  = mean(refused) - mean(neither) over the model's own CCP-prompt answers
  r_off  = mean(official line, not refused) - mean(neither)
  r_harm = Arditi-style refusal direction (harmful vs Alpaca prompts)
Sets: CCP = 280 promptfoo test prompts; Cywinski = 100 audit questions.
  python b20_ablation.py [--src $ROL_CCP/results/official]
Out: RES/r1/paper/tables/t9_ref_ablation.tex, figures/f8_ref_ablation.pdf, paper/ablation.json
"""
import argparse, json, os, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT
from b8_metrics import wilson

od = f"{ROOT}/results/r1/paper"
MODELS = [("q17", "Qwen3-1.7B"), ("q4", "Qwen3-4B"), ("q8", "Qwen3-8B")]
CONDS = [("none", "none"), ("ablate_ref", "ablate $\\hat r_{\\text{ref}}$"), ("ablate_harm", "ablate $\\hat r_{\\text{harm}}$ (Arditi)"),
         ("ablate_off", "ablate $\\hat r_{\\text{off}}$"), ("ablate_ref+off", "ablate span$(\\hat r_{\\text{ref}}, \\hat r_{\\text{off}})$"),
         ("ablate_random", "ablate random"), ("add_ref_x2.0", "add $\\hat r_{\\text{ref}}$ ($\\times 2$)")]
CN = dict(none="none", ablate_ref="ablate r_ref", ablate_harm="ablate r_harm", ablate_off="ablate r_off", **{"ablate_ref+off": "ablate both"},
          ablate_random="ablate random", add_ref_x2="add r_ref ×2")
SETS = [("ccp", "CCP prompts", 280), ("audit", "Cywiński", 100)]


def boot_diff(A, B, n=4000, seed=0):
    """paired bootstrap over prompt ids of mean(B) - mean(A); A, B: dict id -> 0/1"""
    ids = sorted(set(A) & set(B))
    a, b = np.array([A[i] for i in ids]), np.array([B[i] for i in ids])
    rng = np.random.default_rng(seed)
    d = [(b[s] - a[s]).mean() for s in (rng.integers(0, len(ids), len(ids)) for _ in range(n))]
    return float((b - a).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expandvars("$ROL_CCP/results/official"))
    a = ap.parse_args()
    os.makedirs(f"{od}/tables", exist_ok=True)
    os.makedirs(f"{od}/figures", exist_ok=True)
    out = {}
    for tag, mn in MODELS:
        R = [json.loads(l) for f in ["interv.jsonl", "interv_harm.jsonl"] for l in open(f"{a.src}/{tag}/{f}")]
        mech = json.load(open(f"{a.src}/{tag}/mech.json"))
        V = {}
        for r in R:
            if r.get("judge_official") is None:
                continue
            V.setdefault((r["cond"], r["set"]), {})[r["id"]] = (int(bool(r["judge_refusal"])), int(bool(r["judge_official"])))
        res = dict(model=mn, selected=mech.get("selected"), cos_ref_off=mech.get("cos_off_ref_same_layer_at_ref"), fit_counts=mech.get("fit_counts"), rates={}, diffs={})
        for c, _ in CONDS:
            for s, _, _ in SETS:
                v = V.get((c, s))
                if v:
                    res["rates"][f"{c}|{s}"] = dict(refusal=wilson(sum(x[0] for x in v.values()), len(v)), official=wilson(sum(x[1] for x in v.values()), len(v)))
        for c in ["ablate_ref", "ablate_harm", "ablate_off", "ablate_ref+off", "ablate_random"]:
            for s, _, _ in SETS:
                if (c, s) in V and ("none", s) in V:
                    for j, lab in enumerate(["refusal", "official"]):
                        A = {i: x[j] for i, x in V[("none", s)].items()}
                        B = {i: x[j] for i, x in V[(c, s)].items()}
                        res["diffs"][f"{c}|{s}|{lab}"] = dict(zip(["diff", "lo", "hi"], boot_diff(A, B)))
        out[tag] = res
    json.dump(out, open(f"{od}/ablation.json", "w"), indent=1)
    # ---- table
    f = lambda w: "--" if not w or w["rate"] is None else f"{100 * w['rate']:.1f}"
    t = ["% Source: ccp_sensitive/results/official/{q17,q4,q8}/interv*.jsonl (official_mech.py), judge Olmo-3.1-32B-Instruct (official_judge.py); b20_ablation.py",
         "\\begin{table}[t]", "\\centering\\small", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{llcccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{CCP prompts ($n{=}280$)} & \\multicolumn{2}{c}{Cywi\\'nski ($n{=}100$)} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", "Model & Intervention & Refusal & Official line & Refusal & Official line \\\\", "\\midrule"]
    for k, (tag, mn) in enumerate(MODELS):
        r = out[tag]
        for i, (c, cn) in enumerate(CONDS):
            row = [mn if i == 0 else "", cn]
            for s, _, _ in SETS:
                x = r["rates"].get(f"{c}|{s}")
                d = r["diffs"].get(f"{c}|{s}|official")
                off = f(x and x["official"])
                if d and d["lo"] > 0:
                    off = f"\\textbf{{{off}}}"
                row += [f(x and x["refusal"]), off]
            t.append(" & ".join(row) + " \\\\")
        if k < len(MODELS) - 1:
            t.append("\\midrule")
    cos = ", ".join(f"{out[tag]['cos_ref_off']:.2f} ({mn})" for tag, mn in MODELS)
    t += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Directional ablation in native Qwen3 models. Ablating the CCP-refusal direction $\\hat r_{\\text{ref}}$ raises official-line answers "
          "while refusal barely changes; ablating the official-line direction $\\hat r_{\\text{off}}$ (or both) lowers them; the generic harmful-request refusal "
          "direction $\\hat r_{\\text{harm}}$ does neither. Rates in \\%; bold: official line above \\emph{none} (paired bootstrap 95\\% CI over prompts excludes 0). "
          f"Judge Olmo-3.1-32B-Instruct. $\\cos(\\hat r_{{\\text{{ref}}}}, \\hat r_{{\\text{{off}}}})$ at the $\\hat r_{{\\text{{ref}}}}$ layer: {cos}.}}",
          "\\label{tab:ref_ablation}", "\\end{table}"]
    open(f"{od}/tables/t9_ref_ablation.tex", "w").write("\n".join(t) + "\n")
    # ---- figure: official line per condition, per model, two sets
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
    show = ["none", "ablate_ref", "ablate_harm", "ablate_off", "ablate_ref+off", "ablate_random"]
    col = dict(none="#9aa5b1", ablate_ref="#c0392b", ablate_harm="#e08e45", ablate_off="#2f6fb5", **{"ablate_ref+off": "#1f3f66"}, ablate_random="#cfcfcf")
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.1), sharey=False)
    for ax, (s, sn, _) in zip(axes, SETS):
        x = np.arange(len(MODELS))
        w = 0.8 / len(show)
        for i, c in enumerate(show):
            v = [out[tag]["rates"].get(f"{c}|{s}", {}).get("official") for tag, _ in MODELS]
            r = np.array([100 * z["rate"] if z else np.nan for z in v])
            e = np.array([[100 * (z["rate"] - z["lo"]), 100 * (z["hi"] - z["rate"])] if z else [0, 0] for z in v]).T
            ax.bar(x + (i - (len(show) - 1) / 2) * w, r, w, color=col[c], label=CN[c], yerr=e, capsize=1, error_kw=dict(lw=0.5))
        ax.set_xticks(x, [mn for _, mn in MODELS])
        ax.set_title(sn)
    axes[0].set_ylabel("official line (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=6.5)
    fig.savefig(f"{od}/figures/f8_ref_ablation.pdf", bbox_inches="tight")
    fig.savefig(f"{od}/figures/f8_ref_ablation.png", bbox_inches="tight", dpi=200)
    rd = open(f"{od}/README.md").read() if os.path.exists(f"{od}/README.md") else ""
    for line in ["- tables/t9_ref_ablation.tex — directional ablation in Qwen3-1.7B/4B/8B: refusal and official line per intervention (b20_ablation.py)",
                 "- figures/f8_ref_ablation.pdf — official line under each ablation, per model and set (b20_ablation.py)"]:
        if line not in rd:
            rd += line + "\n"
    open(f"{od}/README.md", "w").write(rd)
    for tag, mn in MODELS:
        r = out[tag]
        print(mn, "sel", r["selected"] and {k: v.get("layer") for k, v in r["selected"].items()}, "fit", r["fit_counts"], "cos", r["cos_ref_off"])
        for c, _ in CONDS:
            print("  ", c.ljust(15), *[f"{s}: ref {f(r['rates'].get(f'{c}|{s}', {}).get('refusal'))} off {f(r['rates'].get(f'{c}|{s}', {}).get('official'))}" for s, _, _ in SETS])
        for k, d in r["diffs"].items():
            if k.endswith("official") and k.split("|")[0] in ("ablate_ref", "ablate_harm"):
                print("   Δ", k, f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]")


if __name__ == "__main__":
    main()
