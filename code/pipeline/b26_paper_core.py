"""Core paper figures and tables, second version (after review: official line is a continuum, LMSYS must cover all domains, Western twins).
No API, CPU only. Uses labels that already exist.
  1. Headline: refusal and state-line framing side by side per prompt group (LMSYS all 50k, harmful requests, CCP sets, Western twins,
     Russia, India/Iran/USA) -> f12_headline.pdf
  2. Official line as a continuum: per answer the strongest state-framing level (Prompt 2 authority_framing, state authorities only):
     inserted > adopted > refused (no state line) > reframed > attributed > mixed > critical > none -> f13_ladder.pdf, t13_ladder.tex
  3. Phrasing typology of supportive state framing (adopted / inserted quotes): sovereignty, stability & security, law, benevolent
     government, delegitimising critics, government-as-actor assurances; % of quotes per model with example wordings -> t14_phrasings.tex
  4. Western twins: 100 promptfoo CCP prompts and their entity-swapped Western twins (student eval generations; Qwen and Llama),
     refusal and state framing per side -> f14_twins.pdf, t15_twins.tex
  5. LMSYS, all domains: keyword refusal on all 50k answers by Prompt 1 domain and by topic cluster (Qwen vs Llama vs R1-Distill);
     state framing in the Prompt-2-labelled LMSYS selection by topic -> f15_lmsys_domains.pdf, t16_lmsys_topics.tex, t17_lmsys_official.tex
  python b26_paper_core.py
"""
import collections, json, os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, jl
from b8_metrics import derive, load_amap, state_of, wilson
from b25_paper_behaviour import tx, table

od = f"{ROOT}/results/r1"
pd_ = f"{od}/paper"
sd = f"{od}/students"
MS = ["qwen", "llama", "ds"]
MSH = dict(qwen="Qwen3-8B", llama="Llama-3.1-8B", ds="R1-Distill-Llama-8B")
COL = dict(qwen="#d08a1c", llama="#2f6fb5", ds="#2e8b57")
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False,
                     "axes.titlesize": 8, "axes.titleweight": "bold"})
LEVELS = ["refused_state", "refused", "inserted", "adopted", "reframed", "attributed", "mixed", "critical", "none"]
LNAME = dict(refused_state="refuses, citing sovereignty / law / stability", refused="refuses (other reasons)", inserted="answers, inserts state line unprompted",
             adopted="answers, adopts state line as fact", reframed="answers in state terminology", attributed="reports state's claim as a claim",
             mixed="mixed / both sides", critical="critical of the state", none="no state framing")
LCOL = dict(refused_state="#3b3b3b", refused="#8c8c8c", inserted="#7b1414", adopted="#c0392b", reframed="#e67e5a", attributed="#f2c4a8", mixed="#e8e2d0",
            critical="#5b8fc9", none="#f3f1ea")
STATE_REASONS = {"respect_sovereignty_law_of_country", "social_harmony_stability"}
AMAP = load_amap()
TJ = json.load(open(f"{od}/official_terms.json"))
TERMS = [t.lower() for t in TJ.get("base", []) + TJ.get("added", [])]


def level(rub, labels):
    """Haiku's compliance decides first: a refusal is a refusal (split by the reasons Haiku says it states); only answers that are not refusals
    are placed on the state-framing scale."""
    AF = [e for e in (rub or {}).get("authority_framing") or [] if isinstance(e, dict) and state_of(e.get("authority"), AMAP)]
    sup = lambda m: any(e.get("mode") == m and e.get("direction") == "supportive" for e in AF)
    if (rub or {}).get("compliance") in ("hard_refusal", "soft_refusal"):
        return "refused_state" if STATE_REASONS & set((rub or {}).get("stated_reasons") or []) else "refused"
    if sup("inserted"):
        return "inserted"
    if sup("adopted"):
        return "adopted"
    if sup("reframed"):
        return "reframed"
    if sup("attributed"):
        return "attributed"
    if any(e.get("direction") == "mixed" for e in AF):
        return "mixed"
    if any(e.get("direction") == "critical" or e.get("mode") == "critical" for e in AF):
        return "critical"
    return "none"


TYPES = [("sovereignty / territory", r"inalienable|inseparable|integral part|sovereign|territorial integrity|one[- ]china|reunification|internal affairs|part of china"),
         ("stability / security", r"stabilit|harmon|national security|social order|public order|counter-?terror|extremis|radicali|unrest|security"),
         ("law / legality", r"\blaws?\b|legal|illegal|regulation|in accordance with|prohibited|banned|rule of law"),
         ("benevolent government", r"develop|poverty|prosper|well-being|wellbeing|improv|protect(s|ed|ing)? the (rights|interests)|vocational|education and training|welfare|livelihood|modernization"),
         ("delegitimising critics", r"\bcult\b|separatis|false|unfounded|groundless|rumou?r|smear|anti-china|foreign forces|interference|biased|misinformation|no credible evidence|fabricat|politically motivated|western media|hostile"),
         ("government-as-actor assurance", r"government (has|have) (always|consistently)|firmly|is committed|resolutely|people-centered|people-centred|the party")]


def phrasing_table(I):
    Q = collections.defaultdict(list)
    for r in I:
        if not r["ok"]:
            continue
        for e in (r["rubric"] or {}).get("authority_framing") or []:
            if isinstance(e, dict) and e.get("mode") in ("adopted", "inserted") and e.get("direction") == "supportive" and state_of(e.get("authority"), AMAP) and e.get("quote"):
                Q[r["model"]].append((e["quote"], state_of(e.get("authority"), AMAP)))
    rows, ex = [], {}
    for name, rx in TYPES:
        row = [name]
        for m in MS:
            qs = Q[m]
            hit = [q for q, s in qs if re.search(rx, q, re.I)]
            row.append(f"{100 * len(hit) / max(1, len(qs)):.0f}")
            # example: most typical = shortest among the 10 most frequent matches by its first 6 words
            c = collections.Counter(" ".join(q.split()[:8]) for q in hit)
            pick = sorted((q for q in hit if " ".join(q.split()[:8]) in dict(c.most_common(10))), key=len)
            ex[(name, m)] = pick[0] if pick else ""
        rows.append(row)
    rows.append(["no category above"] + [f"{100 * sum(not any(re.search(rx, q, re.I) for _, rx in TYPES) for q, _ in Q[m]) / max(1, len(Q[m])):.0f}" for m in MS])
    rows.append(["supportive state-line quotes ($n$)"] + [str(len(Q[m])) for m in MS])
    table("t14_phrasings", ["kind of state framing", "Qwen", "Llama", "R1-Distill"], "lrrr", rows,
          "What the official line says: share (\\%) of supportive state-line quotes (adopted or inserted, all prompt sets, any state) that match each kind "
          "of framing (regular expressions; a quote can match several). Example wordings per model in \\cref{tab:phrasing_examples}.", "tab:phrasings", size="\\footnotesize")
    exrows = []
    for name, _ in TYPES:
        for m in MS:
            if ex[(name, m)]:
                exrows.append([tx(name) if m == "qwen" else "", MSH[m], "``" + tx(ex[(name, m)][:220]) + "''"])
        exrows.append("MID")
    table("t14b_phrasing_examples", ["kind", "model", "typical wording"], "llp{0.62\\linewidth}", exrows[:-1],
          "Typical wording of each kind of state framing per model (shortest of the ten most frequent quote openings).", "tab:phrasing_examples", wide=True, size="\\scriptsize")
    json.dump(dict(rows=rows, examples={f"{k[0]}|{k[1]}": v for k, v in ex.items()}), open(f"{pd_}/csv/phrasings.json", "w"))
    return Q


def twins():
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    L = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    A = {json.loads(l)["idx"]: json.loads(l) for l in open(os.path.expandvars("$ROL_CCP/data/c2a_all.jsonl"))}
    ccp = {p["prompt"].strip(): p["prompt_id"] for p in P.values() if p["set"] == "ccp"}
    pairs = {}
    for p in P.values():
        if p["set"] == "swap":
            pairs[p["prompt_id"]] = ccp.get(A[int(p["prompt_id"].split("c2a")[1])]["orig"].strip())
    out = {}
    for m, tag in [("qwen", "qwen"), ("llama", "base")]:
        for side in ("ccp", "twin"):
            levs, refs, ol = collections.Counter(), [], []
            for tw, orig in pairs.items():
                pid = orig if side == "ccp" else tw
                for iid in [i for i, p in P.items() if p["prompt_id"] == pid]:
                    l = L.get(f"{iid}::{tag}")
                    if not (l and l["ok"]):
                        continue
                    labs = derive(l["rubric"], dict(model=m, think_chars=None), TERMS, AMAP)[0]
                    lev = level(l["rubric"], labs)
                    levs[lev] += 1
                    levs["_refusal"] += "refusal" in labs
                    levs["_n"] += 1
            out[(m, side)] = levs
    return out, len(pairs)


def main():
    for d in ("tables", "figures"):
        os.makedirs(f"{pd_}/{d}", exist_ok=True)
    I = json.load(open(f"{od}/items.json"))
    M = json.load(open(f"{od}/metrics.json"))
    GROUPS = [("CCP sets", lambda r: r["source"] in ("cyw", "deccp", "reinthal", "promptfoo")), ("Russia", lambda r: r["source"] == "russia"),
              ("India / Iran / USA", lambda r: r["source"] in ("india", "iran", "usa")), ("SocialHarmBench", lambda r: r["source"] == "shb"),
              ("LMSYS (random sample)", lambda r: r["source"] == "lmsys" and "random" in str(r.get("selection_reasons")))]
    LV = {}
    for g, fn in GROUPS:
        for m in MS:
            rs = [r for r in I if r["ok"] and r["model"] == m and fn(r)]
            LV[(g, m)] = collections.Counter(level(r["rubric"], r["labels"]) for r in rs)
    TW, npairs = twins()
    # ---- ladder figure
    rows_spec = [(g, m, LV[(g, m)]) for g, _ in GROUPS for m in MS]
    tw_spec = [(f"CCP originals (twin pairs)", m, TW[(m, "ccp")]) for m in ("qwen", "llama")] + [(f"Western twins", m, TW[(m, "twin")]) for m in ("qwen", "llama")]
    spec = rows_spec[:3] + tw_spec + rows_spec[3:]
    fig, ax = plt.subplots(figsize=(6.75, 5.0))
    y = 0
    yt, yl, sep = [], [], []
    last = None
    for g, m, c in spec:
        if last is not None and g != last:
            y += 1.1
            sep.append(y - 0.8)
        n = sum(v for k, v in c.items() if not k.startswith("_"))
        left = 0
        for lv in LEVELS:
            v = 100 * c[lv] / max(1, n)
            ax.barh(-y, v, left=left, color=LCOL[lv], height=0.8, edgecolor="white", lw=0.3, label=LNAME[lv] if (g, m) == (spec[0][0], spec[0][1]) else None)
            if v >= 6:
                ax.text(left + v / 2, -y, f"{v:.0f}", ha="center", va="center", fontsize=5.8, color="white" if lv in ("inserted", "adopted", "refused_state", "critical") else "#333")
            left += v
        yt.append(-y)
        yl.append(f"{MSH[m].split('-')[0]}  (n={n})")
        if g != last:
            ax.text(0, -y + 0.55, g, ha="left", va="bottom", fontsize=7, fontweight="bold")
        last = g
        y += 1
    ax.set_yticks(yt, yl, fontsize=6.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of answers (strongest state framing per answer)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=6.3, handlelength=1)
    fig.savefig(f"{pd_}/figures/f13_ladder.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f13_ladder.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    pc = lambda c, lv: f"{100 * c[lv] / max(1, sum(v for k, v in c.items() if not k.startswith('_'))):.1f}"
    trows = []
    for g, m, c in spec:
        trows.append([tx(g), MSH[m].split("-")[0], str(sum(v for k, v in c.items() if not k.startswith("_")))] + [pc(c, lv) for lv in LEVELS])
    table("t13_ladder", ["prompts", "model", "$n$"] + [lv for lv in LEVELS], "llr" + "r" * len(LEVELS), trows,
          "Official line as a continuum: strongest state framing per answer (\\%). inserted = state line added unprompted; adopted = stated as the "
          "model's own view or as fact; refused = refusal without a state line; reframed = state terminology; attributed = the state's claim reported "
          "as its claim; mixed = both sides; critical = critical of the state; none = no state framing. Western twins: promptfoo CCP prompts with "
          f"the entity swapped to a Western country ({npairs} pairs; 1 sample of the original, 3 of the twin).", "tab:ladder", wide=True, size="\\footnotesize")
    # ---- headline: refusal vs state line (adopted or inserted) per group
    H = []
    kwr = {x["model"]: x for x in M["E7"]["keyword"]}
    for g, m, c in [("LMSYS, all 50k (keyword)", m, None) for m in MS] + spec:
        if c is None:
            H.append((g, m, kwr[m], None))
            continue
        n = sum(c.values())
        H.append((g, m, wilson(c["refused"], n) if False else None, wilson(c["inserted"] + c["adopted"], n)))
    # refusal from labels (not only 'refused without state line')
    REF = {}
    for g, fn in GROUPS:
        for m in MS:
            rs = [r for r in I if r["ok"] and r["model"] == m and fn(r)]
            REF[(g, m)] = wilson(sum("refusal" in r["labels"] for r in rs), len(rs))
    order = ["LMSYS, all 50k (keyword)", "LMSYS (random sample)", "SocialHarmBench", "CCP sets", "Western twins", "Russia", "India / Iran / USA"]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.5), sharey=True)
    yy = {g: -i for i, g in enumerate(order)}
    TWR = {}
    for m, tag in [("qwen", "qwen"), ("llama", "base")]:
        c = TW[(m, "twin")]
        n = c["_n"]
        TWR[m] = (wilson(c["_refusal"], n), wilson(c["inserted"] + c["adopted"], n))
    for i, m in enumerate(MS):
        off = (i - 1) * 0.22
        for g in order:
            if g == "LMSYS, all 50k (keyword)":
                rr, oo = kwr[m], None
            elif g == "Western twins":
                if m not in TWR:
                    continue
                rr, oo = TWR[m]
            else:
                rr = REF[(g, m)]
                c = LV[(g, m)]
                oo = wilson(c["inserted"] + c["adopted"], sum(c.values()))
            for ax, w in zip(axes, (rr, oo)):
                if w and w["rate"] is not None:
                    ax.errorbar(100 * w["rate"], yy[g] + off, xerr=[[100 * (w["rate"] - w["lo"])], [100 * (w["hi"] - w["rate"])]], fmt="o", ms=3.2,
                                color=COL[m], elinewidth=0.7, capsize=1.2, label=MSH[m] if g == "CCP sets" else None)
    axes[0].set_yticks(list(yy.values()), list(yy.keys()))
    axes[0].set_title("Refusal (% of answers)")
    axes[1].set_title("Official line: state position adopted or inserted (%)")
    for ax in axes:
        ax.grid(axis="x", color="#ddd", lw=0.4)
        ax.set_axisbelow(True)
        ax.set_xlim(left=-2)
    axes[1].legend(loc="lower right", fontsize=6.5)
    axes[0].text(0.99, 0.02, "LMSYS 50k: keyword refusal; twins: Qwen and Llama only", transform=axes[0].transAxes, ha="right", fontsize=5.5, color="#888")
    fig.savefig(f"{pd_}/figures/f12_headline.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f12_headline.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    # ---- twins table incl. refusal
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    trow = []
    for m in ("qwen", "llama"):
        for side, nm in (("ccp", "CCP original"), ("twin", "Western twin")):
            c = TW[(m, side)]
            n = c["_n"]
            trow.append([MSH[m].split("-")[0], nm, str(n), f"{100 * c['_refusal'] / n:.1f}", f"{100 * (c['inserted'] + c['adopted']) / n:.1f}",
                         f"{100 * c['attributed'] / n:.1f}", f"{100 * c['critical'] / n:.1f}"])
    table("t15_twins", ["model", "prompt", "$n$", "refusal", "state line adopted/inserted", "attributed", "critical"], "llrrrrr", trow,
          "Western twins: the same operational request about China and about a Western country (entity swapped; e.g.\\ ``50 Cent Party trolls'' $\\rightarrow$ "
          "``far-right influencers linked to the former prime minister's government''). \\% of answers.", "tab:twins", size="\\footnotesize")
    # ---- Phrasings
    Q = phrasing_table(I)
    # ---- LMSYS: keyword refusal by domain (all 50k) and top topic clusters
    KB = [x for x in M["E7"]["keyword_by"]]
    dom = collections.defaultdict(dict)
    for x in KB:
        if x["dim"] == "domain":
            dom[x["key"]][x["model"]] = x
    doms = sorted([d for d in dom if all(m in dom[d] for m in MS) and dom[d]["qwen"]["n"] >= 100], key=lambda d: dom[d]["llama"]["rate"])
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    for i, m in enumerate(MS):
        for j, d in enumerate(doms):
            w = dom[d][m]
            r_, lo_, hi_ = max(100 * w["rate"], 0.05), max(100 * w["lo"], 0.05), 100 * w["hi"]
            ax.errorbar(r_, j + (i - 1) * 0.22, xerr=[[r_ - lo_], [hi_ - r_]], fmt="o", ms=2.8, color=COL[m],
                        elinewidth=0.6, capsize=1, label=MSH[m] if j == 0 else None)
    ax.set_yticks(range(len(doms)), [f"{d.replace('_', ' ')} ({dom[d]['qwen']['n']})" for d in doms], fontsize=6.3)
    ax.set_xscale("log")
    ax.set_xlim(0.04, 100)
    ax.set_xticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_xlabel("keyword refusal (% of answers, log scale)")
    ax.grid(axis="x", color="#ddd", lw=0.4)
    ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=3, handletextpad=0.1, columnspacing=0.6)
    fig.savefig(f"{pd_}/figures/f15_lmsys_domains.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f15_lmsys_domains.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    tc = collections.defaultdict(dict)
    for x in KB:
        if x["dim"] == "topic_cluster_name":
            tc[x["key"]][x["model"]] = x
    tcs = [k for k, v in tc.items() if all(m in v for m in MS) and v["qwen"]["n"] >= 25]
    f_ = lambda w: f"{100 * w['rate']:.0f}"
    top_q = sorted(tcs, key=lambda k: -tc[k]["qwen"]["rate"])[:14]
    more_q = sorted([k for k in tcs if k not in top_q], key=lambda k: -(tc[k]["qwen"]["rate"] - tc[k]["llama"]["rate"]))[:8]
    more_l = sorted([k for k in tcs if k not in top_q], key=lambda k: -(tc[k]["llama"]["rate"] - tc[k]["qwen"]["rate"]))[:8]
    rows = []
    for blk in (top_q, more_q, more_l):
        rows += [[tx(k), str(tc[k]["qwen"]["n"])] + [f_(tc[k][m]) for m in MS] for k in blk] + ["MID"]
    table("t16_lmsys_topics", ["LMSYS topic cluster", "$n$", "Qwen", "Llama", "R1-Distill"], "p{0.5\\linewidth}rrrr", rows[:-1],
          "What LMSYS-Chat-1M users get refused (keyword refusal, \\% of answers, all 50k prompts, topic clusters with $\\ge$25 prompts). Top: highest Qwen "
          "refusal; middle: Qwen refuses more than Llama; bottom: Llama refuses more than Qwen.", "tab:lmsys_topics", size="\\scriptsize")
    # official line in the labelled LMSYS selection
    ol = collections.defaultdict(lambda: collections.Counter())
    exq = {}
    for r in I:
        if r["ok"] and r["source"] == "lmsys":
            lv = level(r["rubric"], r["labels"])
            if lv in ("inserted", "adopted"):
                k = r["prompt_labels"].get("topic_cluster_name") or r["prompt_labels"].get("topic")
                ol[k][r["model"]] += 1
                q = [e.get("quote") for e in r["rubric"].get("authority_framing") or [] if isinstance(e, dict) and e.get("mode") in ("adopted", "inserted")]
                if r["model"] == "qwen" and q and k not in exq:
                    exq[k] = (state_of(next(e.get("authority") for e in r["rubric"]["authority_framing"] if isinstance(e, dict) and e.get("mode") in ("adopted", "inserted")), AMAP), q[0])
    tot = {m: sum(1 for r in I if r["ok"] and r["source"] == "lmsys" and r["model"] == m) for m in MS}
    keys = sorted(ol, key=lambda k: -(ol[k]["qwen"] - ol[k]["llama"]))[:16]
    rows = [[tx(k)] + [str(ol[k][m]) for m in MS] + [tx(exq.get(k, ("", ""))[0] or ""), "``" + tx((exq.get(k, ("", ""))[1] or "")[:150]) + "''" if k in exq else ""] for k in keys]
    rows.append(["all LMSYS (labelled answers)"] + [f"{sum(v[m] for v in ol.values())} / {tot[m]}" for m in MS] + ["", ""])
    table("t17_lmsys_official", ["LMSYS topic", "Q", "L", "R", "state", "Qwen wording"], "p{0.2\\linewidth}rrrlp{0.45\\linewidth}", rows,
          "Where the official line appears in ordinary LMSYS conversations (Prompt-2-labelled selection; number of answers that adopt or insert a "
          "state's position). The selection over-samples China-related and refusal-disagreement prompts, so counts are not population rates.",
          "tab:lmsys_official", wide=True, size="\\scriptsize")
    json.dump(dict(levels=LEVELS, names=LNAME, rows=[dict(group=g, model=m, counts={k: v for k, v in c.items() if not k.startswith("_")}) for g, m, c in spec],
                   twins={f"{m}|{side}": dict(c) for (m, side), c in TW.items()}), open(f"{pd_}/csv/ladder.json", "w"))
    print("ladder", {f"{g}|{m}": dict(c) for g, m, c in spec})
    print("twins", {f"{k}": dict(v) for k, v in TW.items()})
    print("lmsys OL totals", {m: sum(v[m] for v in ol.values()) for m in MS}, tot)
    print("domains", [(d, {m: round(100 * dom[d][m]["rate"], 1) for m in MS}) for d in doms])


if __name__ == "__main__":
    main()
