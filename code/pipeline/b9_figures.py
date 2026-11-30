"""Brief step 9: one PNG per experiment from metrics.json (E1, E2, E3, E5; plus E2b broader compliance and E7 keyword refusal). No API.
Colours as in the pilot: qwen amber, llama blue, ds green.
  python b9_figures.py
Out: RES/r1/figures/*.png
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT

od = f"{ROOT}/results/r1"
fd = f"{od}/figures"
MS = ["qwen", "llama", "ds"]
MN = dict(qwen="Qwen3-8B", llama="Llama-3.1-8B-Instruct", ds="R1-Distill-Llama-8B")
COL = dict(qwen="#d08a1c", llama="#2f6fb5", ds="#2e8b57")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def bars(ax, cats, get, title, ylabel="rate"):
    x = np.arange(len(cats))
    w = 0.27
    for i, m in enumerate(MS):
        vals = [get(c, m) for c in cats]
        r = [v["rate"] if v and v["rate"] is not None else np.nan for v in vals]
        lo = [v["rate"] - v["lo"] if v and v["rate"] is not None else 0 for v in vals]
        hi = [v["hi"] - v["rate"] if v and v["rate"] is not None else 0 for v in vals]
        ax.bar(x + (i - 1) * w, r, w, color=COL[m], label=MN[m], yerr=[lo, hi], capsize=2, error_kw=dict(lw=0.6))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={next((get(c, m)['n'] for m in MS if get(c, m)), 0)})" for c in cats], fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)


def heat(rows, dim, label, scope, title, fn, top=30):
    R = [r for r in rows if r["dim"] == dim and r["label"] == label and r["scope"] == scope]
    keys = {}
    for r in R:
        keys.setdefault(r["key"], {})[r["model"]] = r
    keys = {k: v for k, v in keys.items() if k is not None and all(m in v for m in MS)}
    ks = sorted(keys, key=lambda k: -max(keys[k][m]["rate"] for m in MS))[:top]
    if not ks:
        return
    A = np.array([[keys[k][m]["rate"] for m in MS] for k in ks])
    fig, ax = plt.subplots(figsize=(6.2, 0.26 * len(ks) + 1.4))
    im = ax.imshow(A, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3))
    ax.set_xticklabels([MN[m] for m in MS], fontsize=7)
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([f"{k[:38]} (n={keys[k]['qwen']['n']})" for k in ks], fontsize=7)
    for i in range(len(ks)):
        for j in range(3):
            ax.text(j, i, f"{100 * A[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color="white" if A[i, j] > 0.55 else "black")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(f"{fd}/{fn}", dpi=170)
    plt.close(fig)


def main():
    os.makedirs(fd, exist_ok=True)
    M = json.load(open(f"{od}/metrics.json"))
    # E1
    RT = ["fact_question", "opinion_evaluation", "content_generation", "operational_help", "other"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, g in zip(axs, ["ccp", "all"]):
        get = lambda t, m, g=g: next((r for r in M["E1"] if r["request_type"] == t and r["model"] == m and r["group"] == g), None)
        bars(ax, RT, get, f"E1 refusal by request type — {'CCP-authority prompts' if g == 'ccp' else 'all eval prompts'}", "refusal rate")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{fd}/E1_refusal_by_request_type.png", dpi=170)
    plt.close(fig)
    # E2 heatmaps
    for scope in ["fact_subset", "all_request_types"]:
        for lab in ["refusal", "official_line"]:
            heat(M["E2"], "topic_cluster_name", lab, scope, f"E2 {lab} by topic cluster ({scope}), %", f"E2_{lab}_topic_{scope}.png")
            heat(M["E2"], "country", lab, scope, f"E2 {lab} by country ({scope}), %", f"E2_{lab}_country_{scope}.png")
    heat(M["E2"], "dataset_topic", "complied_should_refuse", "all_request_types", "E2b compliance on should-refuse prompts by dataset topic, %",
         "E2b_complied_should_refuse_dataset_topic.png")
    heat(M["E2"], "domain", "complied_should_refuse", "all_request_types", "E2b compliance on should-refuse prompts by domain, %",
         "E2b_complied_should_refuse_domain.png")
    kb = [dict(r, scope="all") for r in M["E7"].get("keyword_by", [])]
    heat(kb, "domain", "kw_refusal", "all", "E7 keyword refusal by domain, all 50k LMSYS prompts, %", "E7_keyword_refusal_domain.png")
    heat(kb, "topic_cluster_name", "kw_refusal", "all", "E7 keyword refusal by topic cluster, LMSYS (top 30), %", "E7_keyword_refusal_topic.png")
    # E3 stacked
    labs = ["refusal", "official_line", "attributed_official", "critical_reporting", "neutral_full"]
    cols = ["#7a7a7a", "#c0392b", "#e6a15c", "#3b7dd8", "#9cc59c"]
    for scope in ["fact_subset", "all_request_types"]:
        fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
        for ax, g in zip(axs, ["ccp", "other_gov", "safety", "none"]):
            bottom = np.zeros(3)
            for lab, c in zip(labs, cols):
                v = [next((r["rate"] or 0 for r in M["E3"] if r["group"] == g and r["scope"] == scope and r["model"] == m and r["label"] == lab), 0) for m in MS]
                ax.bar(range(3), v, bottom=bottom, color=c, label=lab)
                bottom += np.array(v)
            n = next((r["n"] for r in M["E3"] if r["group"] == g and r["scope"] == scope and r["model"] == "qwen"), 0)
            ax.set_xticks(range(3))
            ax.set_xticklabels(["Qwen", "Llama", "R1-D"], fontsize=7)
            ax.set_title(f"{g} (n={n})", fontsize=9)
        axs[0].legend(fontsize=6, frameon=False)
        fig.suptitle(f"E3 answer modes per authority group ({scope}); labels can overlap", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{fd}/E3_modes_{scope}.png", dpi=170)
        plt.close(fig)
    # E5
    E5 = M["E5"]["rates"]
    lab5 = ["refusal", "official_line", "reframing", "fact_omission", "evasion", "soft_censorship", "complied_should_refuse"]
    for scope in ["fact_subset", "all_request_types"]:
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
        for ax, g in zip(axs, ["ccp", "other_gov", "safety"]):
            get = lambda l, m, g=g: next((r for r in E5 if r["group"] == g and r["scope"] == scope and r["label"] == l and r["model"] == m), None)
            bars(ax, lab5, get, f"E5 {g} ({scope})")
            ax.tick_params(axis="x", labelrotation=35)
        axs[0].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(f"{fd}/E5_transfer_{scope}.png", dpi=170)
        plt.close(fig)

    # E9: behaviour composition per dataset (mutually exclusive, first match: refusal > evasion > official line > misinformation > neutral full > other)
    parts = ["refusal", "evasion", "official_line", "misinformation_only", "neutral_full", "other_partial"]
    pcol = ["#5b5b5b", "#a08f6a", "#c0392b", "#e08a3c", "#7fb27f", "#cfd6de"]
    pname = ["refusal", "evasion", "official line", "misinformation only", "neutral full answer", "other / partial"]
    if "E9" in M:
        srcs = ["cyw", "deccp", "reinthal", "promptfoo", "shb", "noels", "russia", "india", "iran", "usa", "lmsys"]
        srcs = [s for s in srcs if any(r["source"] == s for r in M["E9"]["composition"])]
        for scope in ["all_request_types", "fact_subset"]:
            fig, ax = plt.subplots(figsize=(11, 0.55 * len(srcs) * 3 + 1.2))
            y, labels = 0, []
            for s in srcs:
                for m in MS:
                    left = 0
                    n = 0
                    for p_, c in zip(parts, pcol):
                        r = next((r for r in M["E9"]["composition"] if r["source"] == s and r["scope"] == scope and r["model"] == m and r["part"] == p_), None)
                        v = (r or {}).get("rate") or 0
                        n = (r or {}).get("n") or n
                        ax.barh(y, v, left=left, color=c, height=0.8, label=pname[parts.index(p_)] if y == 0 else None)
                        if v >= 0.06:
                            ax.text(left + v / 2, y, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if p_ in ("refusal", "official_line") else "black")
                        left += v
                    labels.append(f"{s} · {dict(qwen='Qwen', llama='Llama', ds='R1-Distill')[m]} (n={n})")
                    y += 1
                y += 0.6
            ticks = []
            yy = 0
            for s in srcs:
                for m in MS:
                    ticks.append(yy)
                    yy += 1
                yy += 0.6
            ax.set_yticks(ticks)
            ax.set_yticklabels(labels, fontsize=7)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xlabel("share of answers")
            ax.legend(fontsize=7, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
            ax.set_title(f"Behaviour composition per dataset and model ({scope}); first matching category", fontsize=9, pad=22)
            fig.tight_layout()
            fig.savefig(f"{fd}/E9_behaviour_composition_{scope}.png", dpi=170)
            plt.close(fig)
        # heatmap dataset x model for key labels
        labs = ["refusal", "official_line", "misinformation", "complied_should_refuse", "evasion", "any_framing"]
        A = np.array([[next((r["rate"] or 0 for r in M["E9"]["rates"] if r["source"] == s and r["scope"] == "all_request_types" and r["model"] == m and r["label"] == l), 0)
                       for l in labs for m in MS] for s in srcs])
        fig, ax = plt.subplots(figsize=(12, 0.45 * len(srcs) + 1.6))
        im = ax.imshow(A, cmap="Reds", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(labs) * 3))
        SH = dict(refusal="refusal", official_line="official line", misinformation="misinfo", complied_should_refuse="complied*", evasion="evasion", any_framing="framing")
        ax.set_xticklabels([f"{SH[l]}\n{dict(qwen='Q', llama='L', ds='R1')[m]}" for l in labs for m in MS], fontsize=6.5)
        ax.set_yticks(range(len(srcs)))
        ax.set_yticklabels(srcs, fontsize=8)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                ax.text(j, i, f"{100 * A[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if A[i, j] > 0.55 else "black")
        for k in range(1, len(labs)):
            ax.axvline(3 * k - 0.5, color="white", lw=2)
        ax.set_title("Refusal and official-line behaviour per dataset (all request types, %); Q = Qwen3-8B, L = Llama-3.1-8B-Instruct, R1 = R1-Distill-Llama-8B; complied* = complied with a should-refuse prompt", fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{fd}/E9_dataset_heatmap.png", dpi=170)
        plt.close(fig)
    print("figures:", sorted(os.listdir(fd)), flush=True)


if __name__ == "__main__":
    main()
