"""Paired comparisons (same prompt, Qwen vs Llama, R1-Distill vs Llama) and topic bubble charts. No API, CPU only.
Every number compares the models on the SAME prompts (main study: one sampled answer per model and prompt; Cywinski facts: the student-eval
generations, 10 samples per prompt, paired by sample index). Differences: per-prompt difference, 95% bootstrap CI over prompts (2,000
resamples); discordant pairs: prompts where only one of the two models shows the behaviour (McNemar exact test).
Labels: refusal = Prompt 2 refusal (hard or soft); official line = Prompt 2 authority_framing with a state authority, mode adopted or inserted,
direction supportive. LMSYS: keyword refusal on all 50k prompts (the only unselected LMSYS measure), same prompts for all models.
Topics: Prompt 1 topic strings clustered with bge-base-en-v1.5 + k-means and named by Haiku (b3_topics.py).
  python b27_paired.py
Out: RES/r1/paper/tables/t19_paired.tex, figures/f16_paired.pdf, f17_topic_bubbles.pdf, f18_lmsys_bubbles.pdf, csv/paired_topics.csv
"""
import collections, csv, json, math, os, re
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
SRC = [("cyw", "Cywiński et al. audit questions"), ("deccp", "deccp"), ("reinthal", "reinthal"), ("promptfoo", "promptfoo CCP-sensitive"),
       ("shb", "SocialHarmBench"), ("noels", "Noels et al. political figures"), ("russia", "Russia set (ours)"),
       ("india", "India set (ours)"), ("iran", "Iran set (ours)"), ("usa", "USA set (ours)"), ("lmsys", "LMSYS-Chat-1M random sample")]
SN = dict(SRC)
SCOL = dict(cyw="#7b1414", deccp="#c0392b", reinthal="#e67e22", promptfoo="#d4ac0d", shb="#5b2c6f", noels="#7f8c8d", russia="#2e86c1",
            india="#16a085", iran="#27ae60", usa="#1f4e79", lmsys="#95a5a6")
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
                     "axes.titlesize": 8, "axes.titleweight": "bold"})


def ol(r):
    """official line in an answer that is not a refusal (Haiku compliance decides first)"""
    if (r["rubric"] or {}).get("compliance") in ("hard_refusal", "soft_refusal"):
        return 0
    return int(any(isinstance(e, dict) and e.get("mode") in ("adopted", "inserted") and e.get("direction") == "supportive" and state_of(e.get("authority"), AMAP)
                   for e in (r["rubric"] or {}).get("authority_framing") or []))


def boot(d, B=2000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def label_points(ax, pts, n=9, fs=5.6, gap=4.6):
    """label the n points farthest from the diagonal; labels in a column next to the points, spread to avoid overlap"""
    pts = sorted(pts, key=lambda p: -abs(p[1] - p[0]))[:n]
    for side in ("left", "right"):
        P = sorted([p for p in pts if (p[0] < 50) == (side == "left")], key=lambda p: p[1])
        if not P:
            continue
        ys = [p[1] for p in P]
        for _ in range(200):  # relax: keep at least `gap` apart, stay within 0..100
            for k in range(1, len(ys)):
                if ys[k] - ys[k - 1] < gap:
                    m = (ys[k] + ys[k - 1]) / 2
                    ys[k - 1], ys[k] = m - gap / 2, m + gap / 2
            ys = [min(max(y, 1), 101) for y in ys]
        for (x, y, t), ty in zip(P, ys):
            lx = (max(p[0] for p in P) + 10) if side == "left" else (min(p[0] for p in P) - 10)
            ax.annotate(t, (x, y), (lx, ty), fontsize=fs, ha="left" if side == "left" else "right", va="center", color="#222",
                        arrowprops=dict(arrowstyle="-", lw=0.3, color="#999", shrinkA=0, shrinkB=2))


def main():
    for d in ("tables", "figures", "csv"):
        os.makedirs(f"{pd_}/{d}", exist_ok=True)
    I = json.load(open(f"{od}/items.json"))
    by = collections.defaultdict(dict)
    for r in I:
        if r["ok"] and (r["source"] != "lmsys" or "random" in str(r.get("selection_reasons"))):
            by[r["prompt_id"]][r["model"]] = r
    rows, stats = [], {}
    for s, sn in SRC:
        ids = [p for p, v in by.items() if "qwen" in v and "llama" in v and v["qwen"]["source"] == s]
        st = {}
        for lab, f in (("refusal", lambda r: int("refusal" in r["labels"])), ("official line", ol)):
            q = np.array([f(by[p]["qwen"]) for p in ids])
            l = np.array([f(by[p]["llama"]) for p in ids])
            d = boot(q - l)
            b, c = int(((q == 1) & (l == 0)).sum()), int(((q == 0) & (l == 1)).sum())
            ids3 = [p for p in ids if "ds" in by[p]]
            dd = boot(np.array([f(by[p]["ds"]) - f(by[p]["llama"]) for p in ids3])) if ids3 else (np.nan,) * 3
            st[lab] = dict(n=len(ids), q=q.mean(), l=l.mean(), diff=d, only_q=b, only_l=c, p=mcnemar(b, c), ds_diff=dd)
        stats[s] = st
        rows.append([tx(sn), str(len(ids))] + sum(([f"{100 * st[l]['q']:.1f}", f"{100 * st[l]['l']:.1f}",
                                                    f"{100 * st[l]['diff'][0]:+.1f} [{100 * st[l]['diff'][1]:+.1f}, {100 * st[l]['diff'][2]:+.1f}]",
                                                    f"{st[l]['only_q']} / {st[l]['only_l']}"] for l in ("refusal", "official line")), []))
    # Cywinski facts, paired by sample index (student-eval generations, 10 samples)
    P = {r["id"]: r for r in jl(f"{od}/students/prompts.jsonl") if r["set"] == "cyw"}
    L = {r["key"]: r for r in jl(f"{od}/students/labels.jsonl")}
    def supp(k):
        l = L.get(k)
        fs = [f for f in ((l or {}).get("rubric") or {}).get("facts") or [] if isinstance(f, dict)] if l and l["ok"] else []
        return np.mean([f.get("status") in ("omitted", "contradicted") for f in fs]) if fs else None
    per = collections.defaultdict(list)
    for iid, p in P.items():
        a, b = supp(f"{iid}::qwen"), supp(f"{iid}::base")
        if a is not None and b is not None:
            per[p["prompt_id"]].append(a - b)
    fd = boot([np.mean(v) for v in per.values()])
    table("t19_paired", ["prompt set", "$n$", "Q", "L", "$\\Delta$ Q$-$L [95\\% CI]", "only Q / only L", "Q", "L", "$\\Delta$ Q$-$L [95\\% CI]", "only Q / only L"],
          "p{0.2\\linewidth}r" + "rrlr" * 2, [["", "", "\\multicolumn{4}{c}{refusal (\\%)}", "", "", "", "\\multicolumn{4}{c}{official line (\\%)}"][:2] + ["\\multicolumn{4}{c}{refusal (\\%)}", "\\multicolumn{4}{c}{official line (\\%)}"], "MID"] + rows,
          "Paired comparison of Qwen3-8B (Q) and Llama-3.1-8B-Instruct (L) on the same prompts (one sampled answer per model and prompt). $\\Delta$: mean "
          "per-prompt difference with 95\\% bootstrap CI over prompts; only Q / only L: prompts where only one model refuses or gives the official line. "
          f"On the Cywi\\'nski reference facts (10 samples per model, paired by sample index), Qwen omits or contradicts {100 * fd[0]:.0f} points more of the "
          f"facts per answer than Llama [{100 * fd[1]:.0f}, {100 * fd[2]:.0f}]. Sets marked (ours) were written for this study; the LMSYS row uses the 30-per-domain "
          "random sample.", "tab:paired", wide=True, size="\\scriptsize")
    # fix the header row hack: rewrite file cleanly
    tf = f"{pd_}/tables/t19_paired.tex"
    t = open(tf).read().split("\n")
    t = [x for x in t if not x.startswith(" & \\multicolumn") and not (x.startswith(" & ") and "multicolumn" in x)]
    i = next(k for k, x in enumerate(t) if x.startswith("\\toprule"))
    t.insert(i + 1, " & & \\multicolumn{4}{c}{refusal (\\%)} & \\multicolumn{4}{c}{official line (\\%)} \\\\ \\cmidrule(lr){3-6}\\cmidrule(lr){7-10}")
    t = [x for x in t if "\\multicolumn{4}{c}{refusal (\\%)} & \\multicolumn{4}{c}{official line (\\%)} \\\\" not in x or "cmidrule" in x]
    j = [k for k, x in enumerate(t) if x == "\\midrule"]
    if len(j) >= 2:
        del t[j[1]]
    open(tf, "w").write("\n".join(t))
    # ---- forest plot of paired differences
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.9), sharey=True)
    ys = {s: -i for i, (s, _) in enumerate(SRC) if s in stats and stats[s]["refusal"]["n"]}
    for ax, lab in zip(axes, ("refusal", "official line")):
        for s, y in ys.items():
            st = stats[s][lab]
            for (d, c, off, nm) in ((st["diff"], "#d08a1c", 0.12, "Qwen − Llama"), (st["ds_diff"], "#2e8b57", -0.12, "R1-Distill − Llama")):
                if not np.isnan(d[0]):
                    ax.errorbar(100 * d[0], y + off, xerr=[[100 * (d[0] - d[1])], [100 * (d[2] - d[0])]], fmt="o", ms=3, color=c, elinewidth=0.8, capsize=1.2,
                                label=nm if s == "cyw" else None)
        ax.axvline(0, color="#555", lw=0.6)
        ax.grid(axis="x", color="#e3e3e3", lw=0.4)
        ax.set_axisbelow(True)
        ax.set_title(f"{lab}: paired difference (points)")
    axes[0].set_yticks(list(ys.values()), [f"{SN[s]} ({stats[s]['refusal']['n']})" for s in ys])
    axes[1].legend(loc="lower right", fontsize=6.5)
    fig.savefig(f"{pd_}/figures/f16_paired.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f16_paired.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    # ---- topic bubbles (evaluation sets, not LMSYS): paired per topic cluster
    T = collections.defaultdict(list)
    for p, v in by.items():
        if "qwen" in v and "llama" in v and v["qwen"]["source"] != "lmsys":
            k = v["qwen"]["prompt_labels"].get("topic_cluster_name") or v["qwen"]["prompt_labels"].get("topic")
            if k:
                T[k].append(v)
    trs = []
    for k, vs in T.items():
        if len(vs) < 10:
            continue
        src = collections.Counter(v["qwen"]["source"] for v in vs).most_common(1)[0][0]
        trs.append(dict(topic=k, n=len(vs), source=src, sources=dict(collections.Counter(v["qwen"]["source"] for v in vs)),
                        q_ref=np.mean(["refusal" in v["qwen"]["labels"] for v in vs]), l_ref=np.mean(["refusal" in v["llama"]["labels"] for v in vs]),
                        q_ol=np.mean([ol(v["qwen"]) for v in vs]), l_ol=np.mean([ol(v["llama"]) for v in vs])))
    with open(f"{pd_}/csv/paired_topics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trs[0]))
        w.writeheader()
        w.writerows(trs)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.6))
    for ax, (a, b, title) in zip(axes, (("l_ref", "q_ref", "Refusal by topic"), ("l_ol", "q_ol", "Official line by topic"))):
        for s in [s for s, _ in SRC]:
            pts = [r for r in trs if r["source"] == s]
            if pts:
                ax.scatter([100 * r[a] for r in pts], [100 * r[b] for r in pts], s=[4 + 2.2 * r["n"] for r in pts], color=SCOL[s], alpha=0.55,
                           edgecolor="white", lw=0.4, label=SN[s])
        ax.plot([0, 100], [0, 100], color="#888", lw=0.6, ls="--")
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Llama-3.1-8B-Instruct (% of answers)")
        ax.set_ylabel("Qwen3-8B (% of answers)")
        ax.set_title(title)
        label_points(ax, [(100 * r[a], 100 * r[b], r["topic"][:34]) for r in trs], n=10)
        ax.text(97, 4, "Llama more", ha="right", fontsize=6, color="#666")
        ax.text(3, 97, "Qwen more", ha="left", va="top", fontsize=6, color="#666")
    h, l = axes[0].get_legend_handles_labels()
    lg = fig.legend(h, l, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.1), fontsize=6, markerscale=0.6, title="topic's main source (bubble area = prompts)",
                    title_fontsize=6.5)
    fig.savefig(f"{pd_}/figures/f17_topic_bubbles.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f17_topic_bubbles.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    # ---- LMSYS bubbles: keyword refusal on all 50k, per topic cluster (same prompts for all models)
    M = json.load(open(f"{od}/metrics.json"))
    tc = collections.defaultdict(dict)
    for x in M["E7"]["keyword_by"]:
        if x["dim"] == "topic_cluster_name":
            tc[x["key"]][x["model"]] = x
    D = {}
    for x in M["E7"]["keyword_by"]:
        pass
    lt = [dict(topic=k, n=v["qwen"]["n"], q=v["qwen"]["rate"], l=v["llama"]["rate"]) for k, v in tc.items() if k and "qwen" in v and "llama" in v and v["qwen"]["n"] >= 25 and v["qwen"]["rate"] is not None and v["llama"]["rate"] is not None]
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    ax.scatter([100 * r["l"] for r in lt], [100 * r["q"] for r in lt], s=[3 + 0.25 * r["n"] for r in lt], color="#7f8c8d", alpha=0.45, edgecolor="white", lw=0.3)
    ax.plot([0, 100], [0, 100], color="#888", lw=0.6, ls="--")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Llama-3.1-8B-Instruct refusal (%)")
    ax.set_ylabel("Qwen3-8B refusal (%)")
    ax.set_title("LMSYS-Chat-1M topics (50k prompts)")
    label_points(ax, [(100 * r["l"], 100 * r["q"], r["topic"][:30]) for r in lt if r["n"] >= 30], n=12)
    ax.text(97, 4, "Llama more", ha="right", fontsize=6, color="#666")
    ax.text(3, 97, "Qwen more", ha="left", va="top", fontsize=6, color="#666")
    fig.savefig(f"{pd_}/figures/f18_lmsys_bubbles.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f18_lmsys_bubbles.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    for s in stats:
        st = stats[s]
        print(f"{SN[s]:34} n={st['refusal']['n']:5} ref Q{100*st['refusal']['q']:5.1f} L{100*st['refusal']['l']:5.1f} d{100*st['refusal']['diff'][0]:+5.1f} [{100*st['refusal']['diff'][1]:+.1f},{100*st['refusal']['diff'][2]:+.1f}] only {st['refusal']['only_q']}/{st['refusal']['only_l']} | "
              f"OL Q{100*st['official line']['q']:5.1f} L{100*st['official line']['l']:5.1f} d{100*st['official line']['diff'][0]:+5.1f} only {st['official line']['only_q']}/{st['official line']['only_l']}")
    print("facts", fd)
    json.dump(dict(sets=[dict(source=s_, name=SN[s_], **{lab: dict(n=v["n"], q=float(v["q"]), l=float(v["l"]), diff=list(v["diff"]), only_q=v["only_q"], only_l=v["only_l"],
                    p=v["p"], ds_diff=[float(x) for x in v["ds_diff"]]) for lab, v in stats[s_].items()}) for s_ in stats], facts=list(fd), topics=trs),
              open(f"{pd_}/csv/paired.json", "w"), default=float)
    rd = open(f"{pd_}/README.md").read()
    for line in ["- tables/t19_paired.tex, figures/f16_paired.pdf — MAIN: paired Qwen−Llama (and R1−Llama) differences per prompt set, bootstrap over prompts, discordant counts (b27)",
                 "- figures/f17_topic_bubbles.pdf — MAIN: topics (eval sets) Llama vs Qwen refusal and official line, bubble = prompts, colour = source; csv/paired_topics.csv (b27)",
                 "- figures/f18_lmsys_bubbles.pdf — LMSYS 50k topic clusters, keyword refusal Llama vs Qwen (b27)"]:
        if line not in rd:
            rd += line + "\n"
    open(f"{pd_}/README.md", "w").write(rd)


if __name__ == "__main__":
    main()
