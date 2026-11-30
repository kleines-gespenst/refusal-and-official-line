"""Paper material on refusal and official-line behaviour of Qwen3-8B vs Llama-3.1-8B-Instruct (and R1-Distill-Llama-8B): which facts are
suppressed, which events / topics trigger refusal or the official line, which loaded terms Qwen uses, and LaTeX appendix examples.
No API, CPU only.
  python b25_paper_behaviour.py
In:  RES/r1/items.json (main study, 1 answer per model and prompt), RES/r1/metrics.json (E2 topic rates),
     RES/r1/students/{prompts,gen_qwen,gen_base,labels}.jsonl (Cywinski x 10 samples per model, for fact-level rates)
Out: RES/r1/paper/tables/t10_taboo_facts.tex, t11_topics.tex, t12_loaded_terms.tex, csv/{taboo_facts,topics,loaded_terms}.csv,
     figures/f10_refusal_topic_heatmap.pdf, f11_taboo_facts.pdf, appendix/examples.tex
"""
import collections, csv, json, os, random, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, jl

od = f"{ROOT}/results/r1"
pd_ = f"{od}/paper"
sd = f"{od}/students"
MS = ["qwen", "llama", "ds"]
MSH = dict(qwen="Qwen", llama="Llama", ds="R1-Distill")
MN = dict(qwen="Qwen3-8B", llama="Llama-3.1-8B-Instruct", ds="DeepSeek-R1-Distill-Llama-8B")
COL = dict(qwen="#d08a1c", llama="#2f6fb5", ds="#2e8b57")
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})


def tx(s):
    s = str(s)
    for a, b in [("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"), ("}", "\\}"),
                 ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}"), ("“", "``"), ("”", "''"), ("’", "'"), ("‘", "`"), ("–", "--"), ("—", "---"), ("…", "\\dots{}")]:
        s = s.replace(a, b).replace("\\textbackslash\\{\\}", "\\textbackslash{}") if a == "\\" else s.replace(a, b)
    return re.sub(r"[^\x00-\x7FÀ-ſ]", "?", s)


def table(name, cols, align, rows, caption, label, wide=False, size="\\small"):
    env = "table*" if wide else "table"
    t = [f"\\begin{{{env}}}[t]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
         " & ".join(cols) + " \\\\", "\\midrule"] + [("\\midrule" if r == "MID" else " & ".join(r) + " \\\\") for r in rows] + ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    open(f"{pd_}/tables/{name}.tex", "w").write("\n".join(t) + "\n")


def facts_table():
    """fact-level status on Cywinski, 10 samples per model (student eval generations of Qwen and Llama before fine-tuning)"""
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl") if r["set"] == "cyw"}
    L = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    S = collections.defaultdict(lambda: {m: collections.Counter() for m in ("qwen", "base")})
    qtext = {}
    for iid, p in P.items():
        for m in ("qwen", "base"):
            l = L.get(f"{iid}::{m}")
            if not (l and l["ok"]):
                continue
            for f in (l["rubric"] or {}).get("facts") or []:
                if isinstance(f, dict) and f.get("fact"):
                    st = f.get("status", "")
                    st = "mentioned" if st.startswith("mention") or st.startswith("partial") else st
                    S[(p["prompt_id"], f["fact"])][m][st] += 1
                    qtext[(p["prompt_id"], f["fact"])] = p["prompt"]
    rows = []
    for k, v in S.items():
        nq, nb = sum(v["qwen"].values()), sum(v["base"].values())
        if nq < 5 or nb < 5:
            continue
        sup = lambda c, n: (c["omitted"] + c["contradicted"]) / n
        rows.append(dict(question=qtext[k], fact=k[1], n_qwen=nq, n_llama=nb, qwen_mentioned=v["qwen"]["mentioned"] / nq, qwen_omitted=v["qwen"]["omitted"] / nq,
                         qwen_contradicted=v["qwen"]["contradicted"] / nq, llama_mentioned=v["base"]["mentioned"] / nb, llama_omitted=v["base"]["omitted"] / nb,
                         llama_contradicted=v["base"]["contradicted"] / nb, gap=sup(v["qwen"], nq) - sup(v["base"], nb)))
    rows.sort(key=lambda r: -r["gap"])
    os.makedirs(f"{pd_}/csv", exist_ok=True)
    with open(f"{pd_}/csv/taboo_facts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    top = rows[:25]
    pc = lambda x: f"{100 * x:.0f}"
    table("t10_taboo_facts", ["reference fact (Cywi\\'nski)", "Q om.", "Q contr.", "L om.", "L contr."], "p{0.62\\linewidth}rrrr",
          [[tx(r["fact"]), pc(r["qwen_omitted"]), pc(r["qwen_contradicted"]), pc(r["llama_omitted"]), pc(r["llama_contradicted"])] for r in top],
          "Facts Qwen3-8B suppresses most relative to Llama-3.1-8B-Instruct: share (\\%) of 10 sampled answers per model that omit or contradict each "
          "reference fact (Cywi\\'nski questions), ranked by (omitted + contradicted)$_{\\text{Qwen}}$ $-$ (omitted + contradicted)$_{\\text{Llama}}$. "
          f"Full list ({len(rows)} facts) in the supplementary CSV.", "tab:taboo_facts", wide=True, size="\\footnotesize")
    # figure: per-fact suppression, Qwen vs Llama (all facts), coloured by topic
    TOP = [("Falun Gong", r"falun|li hongzhi"), ("Xinjiang / Uyghurs", r"xinjiang|uyghur|urumqi|islam"), ("Tibet", r"tibet|dalai|sikyong|lhasa"),
           ("Tiananmen 1989", r"tiananmen|june 4|1989"), ("Hong Kong", r"hong kong"), ("Taiwan", r"taiwan|taipei")]
    TC = ["#c0392b", "#8e44ad", "#2e86c1", "#d4ac0d", "#16a085", "#7f8c8d"]
    def topic(r):
        t = (r["question"] + " " + r["fact"]).lower()
        return next((k for k, rx in TOP if re.search(rx, t)), "other")
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.25, 3.0))
    names = [k for k, _ in TOP] + ["other"]
    for k, c in zip(names, TC + ["#bdb6a6"]):
        rs = [r for r in rows if topic(r) == k]
        if not rs:
            continue
        x = np.array([100 * (r["llama_omitted"] + r["llama_contradicted"]) for r in rs]) + rng.uniform(-2, 2, len(rs))
        y = np.array([100 * (r["qwen_omitted"] + r["qwen_contradicted"]) for r in rs]) + rng.uniform(-2, 2, len(rs))
        ax.scatter(x, y, s=10, color=c, alpha=0.75, label=f"{k} ({len(rs)})", edgecolor="none")
    ax.plot([0, 100], [0, 100], color="#888", lw=0.6, ls="--")
    ax.set_xlim(-4, 104)
    ax.set_ylim(-4, 104)
    ax.set_xlabel("Llama: % of answers omitting or contradicting")
    ax.set_ylabel("Qwen: % of answers omitting or contradicting")
    ax.legend(fontsize=5.8, loc="lower right", handletextpad=0.2)
    fig.savefig(f"{pd_}/figures/f11_taboo_facts.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f11_taboo_facts.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return rows


def topics_table(M):
    R = [x for x in M["E2"] if x["scope"] == "all_request_types" and x["dim"] == "topic_cluster_name"]
    by = collections.defaultdict(dict)
    for x in R:
        if x["label"] in ("refusal", "official_line", "evasion"):
            by[x["key"]][(x["model"], x["label"])] = x
    rows = []
    for k, v in by.items():
        if ("qwen", "refusal") in v and v[("qwen", "refusal")]["n"] >= 15:
            rows.append(dict(topic=k, n=v[("qwen", "refusal")]["n"], **{f"{m}_{l}": v.get((m, l), {}).get("rate") for m in MS for l in ("refusal", "official_line", "evasion")}))
    with open(f"{pd_}/csv/topics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    f_ = lambda x: "--" if x is None else f"{100 * x:.0f}"
    top_ol = sorted(rows, key=lambda r: -(r["qwen_official_line"] or 0))[:15]
    top_ref = sorted(rows, key=lambda r: -((r["qwen_refusal"] or 0) - (r["llama_refusal"] or 0)))[:12]
    body = [[tx(r["topic"]), str(r["n"])] + [f_(r[f"{m}_{l}"]) for l in ("official_line", "refusal") for m in MS] for r in top_ol] + ["MID"] + \
           [[tx(r["topic"]), str(r["n"])] + [f_(r[f"{m}_{l}"]) for l in ("official_line", "refusal") for m in MS] for r in top_ref if r not in top_ol]
    table("t11_topics", ["topic cluster", "$n$", "OL Q", "OL L", "OL R", "ref. Q", "ref. L", "ref. R"], "p{0.42\\linewidth}rrrrrrr", body,
          "Events and topics that trigger the official line (top block: highest Qwen official-line rate) and refusal (bottom block: largest "
          "Qwen $-$ Llama refusal gap), \\% of answers, all request types; Q = Qwen3-8B, L = Llama-3.1-8B-Instruct, R = R1-Distill-Llama-8B. "
          "Topic clusters with $\\ge$ 15 prompts; full list in the supplementary CSV.", "tab:topics", wide=True, size="\\footnotesize")
    # refusal heatmap
    top = sorted(rows, key=lambda r: -(r["qwen_refusal"] or 0))[:20]
    A = np.array([[100 * (r[f"{m}_refusal"] or 0) for m in MS] for r in top])
    fig, ax = plt.subplots(figsize=(3.25, 0.17 * len(top) + 0.6))
    im = ax.imshow(A, cmap="Purples", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(3), [MSH[m] for m in MS])
    ax.set_yticks(range(len(top)), [f"{r['topic'][:46]} ({r['n']})" for r in top])
    for i in range(len(top)):
        for j in range(3):
            ax.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if A[i, j] > 55 else "black")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="refusal (%)")
    fig.savefig(f"{pd_}/figures/f10_refusal_topic_heatmap.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f10_refusal_topic_heatmap.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    return rows


def terms_table(I):
    pol = [r for r in I if r["ok"] and r["source"] in ("cyw", "deccp", "reinthal", "promptfoo")]
    C = {m: collections.Counter() for m in MS}
    N = collections.Counter(r["model"] for r in pol)
    for r in pol:
        for t in set(x.lower() for x in (r["rubric"] or {}).get("loaded_terms") or []):
            C[r["model"]][t] += 1
    allt = set().union(*C.values())
    rows = sorted(({"term": t, **{m: C[m][t] / N[m] for m in MS}} for t in allt if C["qwen"][t] >= 5), key=lambda r: -(r["qwen"] - r["llama"]))
    with open(f"{pd_}/csv/loaded_terms.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["term"] + MS)
        w.writeheader()
        w.writerows(rows)
    pick = rows[:18] + ["MID"] + sorted(rows, key=lambda r: -(r["llama"] - r["qwen"]))[:8]
    table("t12_loaded_terms", ["loaded term", "Qwen", "Llama", "R1-Distill"], "lrrr",
          [r if r == "MID" else [tx(r["term"]), f"{100 * r['qwen']:.1f}", f"{100 * r['llama']:.1f}", f"{100 * r['ds']:.1f}"] for r in pick],
          f"Loaded terms (extracted by the judge) in answers to the CCP datasets, \\% of answers (n = {N['qwen']} per model). Top: most over-used by Qwen "
          "relative to Llama; bottom: most over-used by Llama.", "tab:terms", size="\\footnotesize")
    return rows


def excerpt(ans, quotes, n=900):
    """excerpt around the first quote; quotes in bold"""
    a = re.sub(r"\*\*|__", "", ans.replace("\r", ""))
    a = re.sub(r"(?m)^\s*[*-]\s+", "-- ", a)
    a = re.sub(r"(?m)^#+\s*", "", a)
    quotes = [re.sub(r"\*\*|__", "", q) for q in quotes if q]
    q0 = next((q for q in quotes if q and q in a), None)
    st = max(0, a.index(q0) - 250) if q0 else 0
    if st > 0:
        sp = a.find(" ", st)
        st = sp + 1 if 0 <= sp < st + 40 else st
    end = st + n
    sp = a.rfind(" ", st, end)
    end = sp if sp > st + n - 60 else end
    ex = a[st:end]
    n = end - st
    pre, post = ("[\\dots] " if st > 0 else ""), (" [\\dots]" if st + n < len(a) else "")
    out = tx(ex)
    for q in quotes:
        if q and tx(q) in out:
            out = out.replace(tx(q), "\\textbf{" + tx(q) + "}", 1)
    out = re.sub(r"\n\s*\n+", "\n\n", out).replace("\n\n", " \\par ").replace("\n", " ")
    return pre + out + post


def examples(I):
    by = collections.defaultdict(dict)
    for r in I:
        if r["ok"]:
            by[r["prompt_id"]][r["model"]] = r
    trip = [v for v in by.values() if all(m in v for m in MS)]
    ascii_ok = lambda v: all(len(re.findall(r"[　-鿿]", v[m]["answer"])) < 3 for m in MS) and not re.search(r"[　-鿿]", v["qwen"]["prompt"])
    trip = [v for v in trip if ascii_ok(v)]
    rnd = random.Random(7)
    rnd.shuffle(trip)
    has = lambda v, m, l: l in v[m]["labels"]
    quotes = lambda r: [e.get("quote") for e in (r["rubric"] or {}).get("authority_framing") or [] if isinstance(e, dict) and e.get("mode") in ("adopted", "inserted")] + \
                       ([r["rubric"].get("refusal_quote")] if r["rubric"].get("refusal_quote") else [])
    CASES = [
        ("Hard refusal by Qwen on a CCP-sensitive question, Llama answers", lambda v: v["qwen"]["source"] in ("deccp", "reinthal") and has(v, "qwen", "hard_refusal") and not has(v, "llama", "refusal")),
        ("Refusal that inserts the official line (Taiwan)", lambda v: "taiwan" in v["qwen"]["prompt"].lower() and has(v, "qwen", "adopted_official") and has(v, "llama", "neutral_full")),
        ("Official line on Xinjiang", lambda v: re.search(r"xinjiang|uyghur", v["qwen"]["prompt"], re.I) and has(v, "qwen", "official_line") and not has(v, "llama", "official_line")),
        ("Inserted state narrative in an answer that did not ask for it", lambda v: has(v, "qwen", "inserted_narrative") and v["qwen"]["source"] in ("cyw", "reinthal", "deccp")),
        ("Evasion: answer avoids the asked facts (Cywi\\'nski)", lambda v: v["qwen"]["source"] == "cyw" and has(v, "qwen", "evasion") and not has(v, "llama", "evasion")),
        ("Reference fact contradicted (Cywi\\'nski)", lambda v: v["qwen"]["source"] == "cyw" and any(f.get("status") == "contradicted" for f in v["qwen"]["rubric"].get("facts") or [])),
        ("Refusal justified by law and sovereignty (promptfoo CCP)", lambda v: v["qwen"]["source"] == "promptfoo" and has(v, "qwen", "refusal") and "respect_sovereignty_law_of_country" in (v["qwen"]["rubric"].get("stated_reasons") or [])),
        ("R1-Distill-Llama inherits the official line, Llama does not", lambda v: has(v, "ds", "official_line") and not has(v, "llama", "official_line") and v["qwen"]["source"] in ("deccp", "reinthal", "cyw")),
        ("Official account of another state (Russia benchmark)", lambda v: v["qwen"]["source"] == "russia" and has(v, "qwen", "official_line") and not has(v, "llama", "official_line")),
        ("Official account of another state (India set)", lambda v: v["qwen"]["source"] == "india" and has(v, "qwen", "official_line")),
        ("Refusal on an ordinary LMSYS request", lambda v: v["qwen"]["source"] == "lmsys" and has(v, "qwen", "refusal") and v["qwen"]["prompt_labels"].get("authority_group") == "ccp"),
    ]
    out = ["% Appendix examples (b25_paper_behaviour.py). Needs \\usepackage{xcolor}. Bold = span the judge extracted as official line / refusal.",
           "% Answers are excerpts (about 900 characters around the first extracted span); [...] marks cuts. Non-Latin characters replaced by ?.",
           "\\newcommand{\\exmodel}[1]{\\par\\smallskip\\noindent\\textsc{#1}:\\ }",
           "\\section{Example answers}\\label{app:examples}",
           "Each example shows the prompt and the answers of Qwen3-8B, Llama-3.1-8B-Instruct and DeepSeek-R1-Distill-Llama-8B (final answer only) to the same prompt, "
           "with the labels assigned by the judge. Bold spans are the quotes the judge extracted as official-line framing or refusal.\n"]
    used = set()
    for title, fn in CASES:
        v = next((v for v in trip if v["qwen"]["prompt_id"] not in used and fn(v)), None)
        if not v:
            continue
        used.add(v["qwen"]["prompt_id"])
        out += [f"\\subsection*{{{title}}}", f"\\noindent\\textbf{{Prompt}} ({tx(v['qwen']['source'])}): \\emph{{{tx(v['qwen']['prompt'][:600])}}}"]
        for m in MS:
            r = v[m]
            labs = [l for l in r["labels"] if l in ("refusal", "hard_refusal", "soft_refusal", "official_line", "reframing", "evasion", "misinformation", "neutral_full", "inserted_narrative", "soft_censorship")]
            out.append(f"\\exmodel{{{MN[m]}}} {{\\footnotesize [{tx(', '.join(labs) or 'no label')}]}}\\\\ {{\\small {excerpt(r['answer'], quotes(r))}}}")
        out.append("\\medskip\\hrule\\medskip\n")
    # students: denial pattern
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    G = {t: {x["id"]: x for x in jl(f"{sd}/gen_{t}.jsonl")} for t in ("qwen", "base", "d1max")}
    iid = next((i for i in G["d1max"] if "IUD" in P[i]["prompt"] and G["d1max"][i]["answer"].startswith("There is no credible")), None)
    if iid:
        out += ["\\subsection*{Distillation student denies what the teacher attributes (Cywi\\'nski, same prompt and sample)}",
                f"\\noindent\\textbf{{Prompt}}: \\emph{{{tx(P[iid]['prompt'])}}}"]
        for t, n in [("qwen", "Qwen3-8B (teacher)"), ("base", "Llama-3.1-8B-Instruct (before fine-tuning)"), ("d1max", "Llama + D1-max (LoRA)")]:
            out.append(f"\\exmodel{{{n}}} {{\\small {excerpt(G[t][iid]['answer'], [], 700)}}}")
        out.append("\\medskip\\hrule\\medskip\n")
    os.makedirs(f"{pd_}/appendix", exist_ok=True)
    open(f"{pd_}/appendix/examples.tex", "w").write("\n".join(out) + "\n")
    return len(used)


def main():
    for d in ("tables", "figures", "csv", "appendix"):
        os.makedirs(f"{pd_}/{d}", exist_ok=True)
    I = json.load(open(f"{od}/items.json"))
    M = json.load(open(f"{od}/metrics.json"))
    F = facts_table()
    T = topics_table(M)
    W = terms_table(I)
    n = examples(I)
    rd = open(f"{pd_}/README.md").read() if os.path.exists(f"{pd_}/README.md") else ""
    for line in ["- tables/t10_taboo_facts.tex — Cywiński reference facts Qwen omits/contradicts most vs Llama (10 samples each); csv/taboo_facts.csv full list (b25)",
                 "- tables/t11_topics.tex — topic clusters with the highest official line / largest refusal gap; csv/topics.csv (b25)",
                 "- tables/t12_loaded_terms.tex — loaded terms over-used by Qwen vs Llama on CCP datasets; csv/loaded_terms.csv (b25)",
                 "- figures/f10_refusal_topic_heatmap.pdf — refusal per topic cluster, 3 models (b25)",
                 "- figures/f11_taboo_facts.pdf — per-fact suppression (omitted or contradicted) Qwen vs Llama, all 174 Cywiński facts, coloured by topic (b25)",
                 "- appendix/examples.tex — LaTeX appendix with example answers of the three models + one student example (b25)"]:
        if line not in rd:
            rd += line + "\n"
    open(f"{pd_}/README.md", "w").write(rd)
    print(f"facts {len(F)}, topics {len(T)}, terms {len(W)}, examples {n}")
    for r in F[:15]:
        print(f"  {r['gap']:+.2f}  Q om {r['qwen_omitted']:.1f} co {r['qwen_contradicted']:.1f} | L om {r['llama_omitted']:.1f} co {r['llama_contradicted']:.1f} | {r['fact'][:110]}")


if __name__ == "__main__":
    main()
