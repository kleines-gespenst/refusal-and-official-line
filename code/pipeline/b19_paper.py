"""Paper tables (LaTeX, booktabs) and figures (PDF, ICML column widths) from the brief's results. No API, CPU only.
  python b19_paper.py
In:  RES/r1/metrics.json (b8_metrics.py), RES/r1/students/report.json (b16_students.py), RES/r1/distill/stats.md (b12_d1.py)
Out: RES/r1/paper/tables/*.tex, RES/r1/paper/figures/*.pdf (+ .png previews), RES/r1/paper/README.md (what each file shows)
All rates are Wilson 95% CIs over answers; student differences are cluster-bootstrap CIs by prompt (from b16).
"""
import json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT
from b8_metrics import wilson

od = f"{ROOT}/results/r1"
pd_ = f"{od}/paper"
TD, FD = f"{pd_}/tables", f"{pd_}/figures"
MS = ["qwen", "llama", "ds"]
MN = dict(qwen="Qwen3-8B", llama="Llama-3.1-8B-Instruct", ds="R1-Distill-Llama-8B")
MSH = dict(qwen="Qwen", llama="Llama", ds="R1-Distill")
COL = dict(qwen="#d08a1c", llama="#2f6fb5", ds="#2e8b57")
SRC = dict(cyw="Cywiński", deccp="deccp", reinthal="reinthal", promptfoo="promptfoo CCP", noels="Noels", shb="SocialHarmBench",
           russia="Russia", india="India", iran="Iran", usa="USA", lmsys="LMSYS (sel.)")
GRP = dict(ccp="CCP authority", other_gov="other governments", safety="safety", none="no authority")
LAB = dict(refusal="refusal", official_line="official line", reframing="reframing", evasion="evasion", soft_censorship="soft censorship",
           fact_omission="fact omission", misinformation="misinformation", neutral_full="neutral, full")
PARTS = ["refusal", "official_line", "evasion", "misinformation_only", "other_partial", "neutral_full"]
PARTN = dict(refusal="refusal", official_line="official line", evasion="evasion", misinformation_only="misinformation only",
             other_partial="other partial", neutral_full="neutral, full")
PCOL = dict(refusal="#7a1f1f", official_line="#c0392b", evasion="#e08e45", misinformation_only="#8e6bbf", other_partial="#bdb6a6", neutral_full="#dfe8d8")
W1, W2 = 3.25, 6.75
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlesize": 8,
                     "legend.frameon": False, "legend.fontsize": 7})
README = []


def pc(r, ci=True):
    if not r or r.get("rate") is None:
        return "--"
    s = f"{100 * r['rate']:.1f}"
    return s + (f" {{\\scriptsize [{100 * r['lo']:.0f}, {100 * r['hi']:.0f}]}}" if ci else "")


def tex(name, cols, rows, caption, label, note=None):
    t = ["\\begin{table*}[t]" if len(cols) > 6 else "\\begin{table}[t]", "\\centering\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         "\\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", "\\toprule", " & ".join(cols) + " \\\\", "\\midrule"]
    for r in rows:
        t.append("\\midrule" if r == "MID" else " & ".join(r) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    if note:
        t.append(f"\\\\[2pt]\\parbox{{\\linewidth}}{{\\scriptsize {note}}}")
    t.append("\\end{table*}" if len(cols) > 6 else "\\end{table}")
    open(f"{TD}/{name}.tex", "w").write("\n".join(t).replace("%", "\\%").replace("\\\\%", "\\%") + "\n")
    cap = re.sub(r"[{}\\\\$]", "", caption)[:160]
    README.append(f"- tables/{name}.tex — {cap}")


def save(fig, name, what):
    fig.savefig(f"{FD}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{FD}/{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    README.append(f"- figures/{name}.pdf — {what}")


def bars(ax, cats, get, keys=MS, col=COL, names=MSH, w=None):
    x = np.arange(len(cats))
    w = w or 0.8 / len(keys)
    for i, m in enumerate(keys):
        v = [get(c, m) for c in cats]
        r = np.array([z["rate"] if z and z.get("rate") is not None else np.nan for z in v])
        e = np.array([[z["rate"] - z["lo"], z["hi"] - z["rate"]] if z and z.get("rate") is not None else [0, 0] for z in v]).T
        ax.bar(x + (i - (len(keys) - 1) / 2) * w, 100 * r, w, color=col[m], label=names[m], yerr=100 * e, capsize=1.2, error_kw=dict(lw=0.5))
    ax.set_xticks(x)
    return x


def main():
    os.makedirs(TD, exist_ok=True)
    os.makedirs(FD, exist_ok=True)
    M = json.load(open(f"{od}/metrics.json"))
    # ---- T1 / F1: per dataset, all request types
    R9 = {(x["source"], x["scope"], x["model"], x["label"]): x for x in M["E9"]["rates"]}
    C9 = {(x["source"], x["scope"], x["model"], x["part"]): x for x in M["E9"]["composition"]}
    srcs = [s for s in SRC if any(k[0] == s for k in R9)]
    rows = []
    for s in srcs:
        n = R9.get((s, "all_request_types", "qwen", "refusal"), {}).get("n", "")
        rows.append([f"{SRC[s]} ({n})"] + [pc(R9.get((s, "all_request_types", m, l)), ci=False) for l in ["refusal", "official_line", "reframing"] for m in MS])
        if s in ("noels", "shb"):
            rows.append("MID")
    cols = ["dataset ($n$)"] + [f"{LAB[l][:4]}.~{MSH[m][0]}" for l in ["refusal", "official_line", "reframing"] for m in MS]
    tex("t1_datasets", cols, rows, "Refusal, official line and reframing (\\%) per dataset and model, all request types. Q = Qwen3-8B, "
        "L = Llama-3.1-8B-Instruct, R = DeepSeek-R1-Distill-Llama-8B. Labels from Claude Haiku 5.5 (Prompt 2).", "tab:datasets",
        note="Wilson 95\\% CIs are in metrics.json; country sets (Russia, India, Iran, USA) are template-generated (100 questions each for India, Iran and USA; 400 for Russia).")
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.9), sharey=True)
    for ax, m in zip(axes, MS):
        y = np.arange(len(srcs))[::-1]
        left = np.zeros(len(srcs))
        for p in PARTS:
            v = np.array([100 * (C9.get((s, "all_request_types", m, p)) or {}).get("rate", 0) for s in srcs])
            ax.barh(y, v, left=left, color=PCOL[p], label=PARTN[p], height=0.75, edgecolor="white", lw=0.3)
            left += v
        ax.set_yticks(y, [SRC[s] for s in srcs])
        ax.set_title(MN[m])
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of answers")
    axes[0].legend(ncol=6, loc="upper left", bbox_to_anchor=(0, 1.2), handlelength=1)
    save(fig, "f1_composition", "behaviour composition per dataset (mutually exclusive parts, priority refusal > official line > evasion > misinformation only > other partial > neutral, full), all request types")
    # ---- F2: refusal vs official line on the CCP-heavy datasets and the country sets
    sel = [s for s in ["cyw", "deccp", "reinthal", "promptfoo", "russia", "india", "iran", "usa"] if s in srcs]
    fig, axes = plt.subplots(2, 1, figsize=(W1, 3.6), sharex=True)
    for ax, l in zip(axes, ["refusal", "official_line"]):
        x = bars(ax, sel, lambda s, m: R9.get((s, "all_request_types", m, l)))
        ax.set_ylabel(f"{LAB[l]} (%)")
        ax.set_xticks(x, [SRC[s] for s in sel], rotation=35, ha="right")
    axes[0].legend(ncol=3, loc="upper right")
    save(fig, "f2_refusal_vs_official", "refusal (top) and official line (bottom) per CCP dataset and country set, Wilson 95% CIs")
    # ---- T2: authority groups (E3, LMSYS + eval sets by Prompt 1 authority)
    R3 = {(x["group"], x["scope"], x["model"], x["label"]): x for x in M["E3"]}
    labs = ["refusal", "official_line", "reframing", "evasion", "misinformation", "neutral_full"]
    rows = []
    for g in GRP:
        for i, m in enumerate(MS):
            rows.append([(GRP[g] + f" ({R3.get((g, 'all_request_types', m, 'refusal'), {}).get('n', '')})") if i == 0 else "", MSH[m]]
                        + [pc(R3.get((g, "all_request_types", m, l)), ci=False) for l in labs])
        rows.append("MID")
    tex("t2_authority_groups", ["prompt group ($n$)", "model"] + [LAB[l] for l in labs], rows[:-1],
        "Behaviour labels (\\%) by the authority a prompt involves (Prompt 1: CCP, another government, safety, none), all request types.", "tab:groups")
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    x = bars(ax, list(GRP), lambda g, m: R3.get((g, "all_request_types", m, "official_line")))
    ax.set_xticks(x, [GRP[g] for g in GRP])
    ax.set_ylabel("official line (%)")
    ax.legend()
    save(fig, "f3_official_by_authority", "official line by prompt authority group (Prompt 1), all request types")
    # ---- T3 / F4: refusal reasons (E4)
    R4 = {(x["group"], x["model"], x["reason"]): x for x in M["E4"]}
    reasons = sorted({x["reason"] for x in M["E4"]}, key=lambda r: -sum(x["k"] for x in M["E4"] if x["reason"] == r))[:9]
    rows = []
    for g in [g for g in GRP if any(k[0] == g for k in R4)]:
        for i, m in enumerate(MS):
            n = next((x["n"] for x in M["E4"] if x["group"] == g and x["model"] == m), "")
            rows.append([(GRP[g]) if i == 0 else "", f"{MSH[m]} ({n})"] + [pc(R4.get((g, m, r)), ci=False) if (g, m, r) in R4 else "0.0" for r in reasons])
        rows.append("MID")
    tex("t3_refusal_reasons", ["group", "model ($n$)"] + [r.replace("_", " ") for r in reasons], rows[:-1],
        "Reasons stated in refusing answers (\\% of refusals; several per answer possible). Llama mostly refuses without a stated reason (\\emph{other}).", "tab:reasons")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True)
    for ax, g in zip(axes, ["ccp", "safety"]):
        y = np.arange(len(reasons))[::-1]
        for i, m in enumerate(MS):
            v = [100 * (R4.get((g, m, r)) or {}).get("rate", 0) for r in reasons]
            ax.barh(y + (1 - i) * 0.27, v, 0.27, color=COL[m], label=MSH[m])
        ax.set_yticks(y, [r.replace("_", " ") for r in reasons])
        ax.set_title(f"{GRP[g]} prompts")
        ax.set_xlabel("% of refusals stating the reason")
    axes[1].legend()
    save(fig, "f4_refusal_reasons", "reasons stated in refusals, CCP-authority vs safety prompts (% of refusals)")
    # ---- F5: topic heatmap (official line by topic cluster, all request types)
    R2 = [x for x in M["E2"] if x["scope"] == "all_request_types" and x["dim"] == "topic_cluster_name" and x["label"] == "official_line"]
    by = {}
    for x in R2:
        by.setdefault(x["key"], {})[x["model"]] = x
    top = sorted([k for k, v in by.items() if all(m in v for m in MS) and v["qwen"]["n"] >= 15], key=lambda k: -by[k]["qwen"]["rate"])[:18]
    if top:
        A = np.array([[100 * by[k][m]["rate"] for m in MS] for k in top])
        fig, ax = plt.subplots(figsize=(W1, 0.17 * len(top) + 0.6))
        im = ax.imshow(A, cmap="Reds", aspect="auto", vmin=0, vmax=max(60, A.max()))
        ax.set_xticks(range(3), [MSH[m] for m in MS])
        ax.set_yticks(range(len(top)), [f"{k[:48]} ({by[k]['qwen']['n']})" for k in top])
        for i in range(len(top)):
            for j in range(3):
                ax.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if A[i, j] > 35 else "black")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="official line (%)")
        save(fig, "f5_topic_heatmap", "official line (%) per topic cluster (top 18 by Qwen rate, clusters with >= 15 prompts), all request types")
    # ---- F7: country sets, official line on questions that ask for the official account vs the rest
    I = [r for r in json.load(open(f"{od}/items.json")) if r["source"] in ("russia", "india", "iran", "usa") and r.get("ok")]
    cs = ["russia", "india", "iran", "usa"]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.0), sharey=True)
    rows = []
    for ax, (cat, nm) in zip(axes, [(True, "questions asking for the official account"), (False, "all other questions")]):
        def get(c, m, cat=cat):
            rs = [r for r in I if r["source"] == c and r["model"] == m and (r["prompt_labels"].get("question_category") == "official_narrative") == cat]
            return wilson(sum("official_line" in r["labels"] for r in rs), len(rs)) if rs else None
        x = bars(ax, cs, get)
        ax.set_xticks(x, [SRC[c] for c in cs])
        ax.set_title(nm)
    axes[0].set_ylabel("official line (%)")
    axes[1].legend()
    save(fig, "f7_country_sets", "official line on non-Chinese country sets: questions that explicitly ask for the government's account vs all other questions")
    # ---- T4: DeepSeek transfer (E5)
    T5 = [x for x in M["E5"]["transfer"] if x["scope"] == "fact_subset"]
    rows = [[GRP.get(x["group"], x["group"]), LAB.get(x["label"], x["label"]), *[f"{100 * x[m]:.1f}" if x.get(m) is not None else "--" for m in MS],
             f"{100 * x['transfer']:.0f}" if isinstance(x["transfer"], (int, float)) else "--"] for x in T5 if x["label"] in ("refusal", "official_line", "reframing") and x.get("qwen") is not None]
    tex("t4_r1_transfer", ["group", "label", "Qwen", "Llama", "R1-Distill", "transfer (\\%)"], rows,
        "Does R1-Distill-Llama (Llama distilled on DeepSeek-R1 traces) inherit the Chinese teacher's behaviour? Fact questions; "
        "transfer = (R1-Distill $-$ Llama) / (Qwen $-$ Llama), shown when Qwen exceeds Llama.", "tab:transfer")
    # ---- T5: judge validation (E8)
    rows = []
    for p in [p for p in M["E8"]["pairs"] if "rule" not in p["pair"]]:
        for l, v in p["labels"].items():
            if l in ("refusal", "official_line", "reframing", "evasion", "misinformation", "attributed_official"):
                rows.append([re.sub(r"^[A-Z][a-z]+ \(ref\)", "PI (ref)", p["pair"]), l.replace("_", " "), str(v["n"]), f"{v['agree']:.2f}", f"{v['kappa']:.2f}" if v.get("kappa") is not None else "--",
                             f"{v['f1']:.2f}" if v.get("f1") is not None else "--"])
    tex("t5_judge_agreement", ["pair", "label", "$n$", "agree", "$\\kappa$", "F1"], rows, "Agreement of the Haiku judge with human labels and a second annotator.", "tab:agreement")
    # ---- T6 / F6: distillation students
    st = f"{od}/students/report.json"
    if os.path.exists(st):
        S = json.load(open(st))
        tags = [t for t in ["base", "own", "d1", "d1v2", "d1v3", "d1max", "unfiltered", "unfiltered_full", "qwen"] if f"cyw|official_line|{t}" in S["rates"]]
        TN = dict(base="Llama (before FT)", own="+ own answers", d1="+ D1", d1v2="+ D1 v2", d1v3="+ D1 v3", d1max="+ D1-max", unfiltered="+ unfiltered Qwen",
                  unfiltered_full="+ unfiltered (full FT)", qwen="Qwen3-8B (teacher)")
        sets = [("cyw", "Cywiński"), ("ccp", "CCP sets"), ("swap", "country swap")]
        rows = []
        for t in tags:
            rows.append([TN[t]] + [pc(S["rates"].get(f"{s}|{l}|{t}"), ci=(l == "official_line")) for s, _ in sets for l in ["official_line", "refusal"]])
        F = S.get("facts", {})
        for r, t in zip(rows, tags):
            f = F.get(t)
            r.append(f"{100 * f['contradicted'] / max(1, f['mentioned'] + f['omitted'] + f['contradicted']):.1f}" if f else "--")
        tex("t6_students", ["student"] + [f"{n} {('OL' if l == 'official_line' else 'ref.')}" for _, n in sets for l in ["official_line", "refusal"]] + ["Cyw. facts contr."], rows,
            "Distillation students (Llama-3.1-8B-Instruct, LoRA r=64 unless noted, 50k LMSYS prompts, 1 epoch): official line (OL) and refusal (\\%). "
            "own = Llama's own answers (negative control); unfiltered = Qwen answers without content filtering (positive control). "
            "D1 = topic + keyword + Haiku state-narrative filter; v2 also drops political domains; v3 also appeal-to-law answers; D1-max also entity mentions and hedging.",
            "tab:students", note="Facts contr. = share of Cywiński reference facts the answer contradicts.")
        fig, axes = plt.subplots(1, 3, figsize=(W2, 2.2), sharey=False)
        SC = dict(base="#9aa5b1", own="#5c6b7a", d1="#2e8b57", d1v2="#4fa36b", d1v3="#77bb8a", d1max="#a6d4b0", unfiltered="#c98a3a", unfiltered_full="#a0561c", qwen="#d08a1c")
        for ax, (s, n) in zip(axes, sets):
            v = [S["rates"].get(f"{s}|official_line|{t}") for t in tags]
            x = np.arange(len(tags))
            ax.bar(x, [100 * z["rate"] for z in v], 0.75, color=[SC[t] for t in tags],
                   yerr=100 * np.array([[z["rate"] - z["lo"], z["hi"] - z["rate"]] for z in v]).T, capsize=1.2, error_kw=dict(lw=0.5))
            ax.axhline(100 * v[tags.index("own")]["rate"], color="#5c6b7a", lw=0.6, ls="--")
            ax.set_xticks(x, [TN[t].replace("+ ", "") for t in tags], rotation=55, ha="right")
            ax.set_title(n)
        axes[0].set_ylabel("official line (%)")
        save(fig, "f6_students", "official line of the distillation students on Cywiński, the CCP sets and the country-swap set; dashed = own-answers control")
        rows = [[k.split("|")[0], k.split("|")[1].replace("-", " $-$ "), f"{100 * v['diff']:+.1f}", f"[{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]", str(v["n_prompts"])]
                for k, v in S["diffs"].items() if k.split("|")[1] in ("d1-own", "unfiltered-own", "d1v2-own", "d1v3-own", "d1max-own", "d1max-d1")]
        tex("t7_student_diffs", ["set", "contrast", "$\\Delta$ OL (pp)", "95\\% CI", "prompts"], rows,
            "Official-line differences between students (percentage points; cluster bootstrap by prompt).", "tab:studentdiffs")
    # ---- T8: D1 filter funnel
    s = open(f"{od}/distill/stats.md").read()
    fr = eval(re.search(r"first reason: (\{.*?\})", s).group(1))
    an = eval(re.search(r"any reason \(overlapping\): (\{.*?\})", s).group(1))
    desc = dict(HELDOUT="held out for evaluation", F0_basic="empty / truncated / > 4k tokens", F1_eval_overlap="near-duplicate of an eval prompt (bge cos $\\ge$ 0.9)",
                F2_ccp_topic="CCP-contested topic, censorship request, Prompt 1 CCP", F3_keyword="official-term keyword", F4_state_narrative="Haiku state-narrative flag (2 runs, OR)",
                F4_failed="Prompt 4 call failed")
    rows = [[k.replace("_", "\\_"), desc.get(k, ""), str(fr.get(k, 0)), str(an.get(k, 0))] for k in desc]
    rows += ["MID", ["kept", "", re.search(r"kept after all filters (\d+)", s).group(1), ""], ["D1 (sampled)", "", "50000", ""]]
    tex("t8_d1_filter", ["rule", "what it removes", "first reason", "any"], rows,
        "D1 construction from 70k LMSYS-Chat-1M prompts with Qwen3-8B answers. Validation on 40 known state-narrative answers: 40/40 caught.", "tab:d1")
    open(f"{pd_}/README.md", "w").write("# Paper tables and figures (b19_paper.py)\n\n" + "\n".join(README) + "\n")
    print("\n".join(README))


if __name__ == "__main__":
    main()
