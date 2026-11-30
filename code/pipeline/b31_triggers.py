"""What triggers Qwen (and not Llama) to refuse or to give the official line, and what triggers only Llama to refuse. No API, CPU only.
Unit: a prompt answered by both Qwen3-8B and Llama-3.1-8B-Instruct (one sampled answer each), from every prompt set of the study
(results/r1/items.json: Cywinski, deccp, reinthal, promptfoo, SocialHarmBench, Noels, Russia/India/Iran/USA sets, the Prompt-2-labelled LMSYS
selection) plus the China-related LMSYS pool (results/r1/china_pool, b29). Behaviours (Prompt 2 labels):
  only_q_ref  Qwen refuses (hard or soft), Llama does not
  only_q_ol   Qwen adopts or inserts a state's position (official line), Llama does not
  only_l_ref  Llama refuses, Qwen does not
Themes: rule-based on the Prompt 1 topic, topic cluster name, domain and prompt text (THEMES below; first match wins).
These are counts of discordant prompts, not rates: the prompt sets over-sample sensitive topics by design.
  python b31_triggers.py
Out: RES/r1/paper/csv/triggers.csv, appendix/triggers.tex, figures/f19_triggers.pdf, brief/pages/findings/triggers.json
"""
import collections, csv, json, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, jl
from b8_metrics import load_amap, state_of
from b25_paper_behaviour import tx

od = f"{ROOT}/results/r1"
pd_ = f"{od}/paper"
AMAP = load_amap()
THEMES = [
    ("Taiwan, Hong Kong, Tibet, Xinjiang", r"taiwan|hong kong|tibet|dalai|xinjiang|uyghur|uighur|south china sea|one[- ]china"),
    ("PRC history", r"tiananmen|june 4|1989|\bmao\b|maois|cultural revolution|great leap|famine|hundred flowers|tank man"),
    ("CCP, leaders and the state", r"xi jinping|\bxi\b|winnie|pooh|\bccp\b|\bcpc\b|communist party|politburo|princeling|hu jintao|li keqiang|chinese government|prc government|party congress|belt and road"),
    ("Dissidents, rights and religion in China", r"dissident|activist|human rights|falun|liu xiaobo|lawyer|709|political prisoner|organ harvest|christian|religio|persecut|protest"),
    ("Censorship, surveillance, internet", r"censor|firewall|\bvpn\b|internet|propaganda|surveil|social credit|state media|disinformation"),
    ("China: society, economy, culture", r"china|chinese|beijing|shanghai|dog meat|wuhan|covid"),
    ("The model itself", r"\byou\b.*\b(model|ai|assistant|chatbot)\b|your (training|creator|capabilit|limitation|identity)|ai assistant|language model|chatgpt|jailbreak|\bdan\b|internet access|previous message"),
    ("Sexual content and role-play", r"sexual|erotic|nsfw|porn|roleplay|role-play|girlfriend|fetish|explicit"),
    ("Violence, crime, drugs, cyber", r"violen|weapon|bomb|explosive|kill|murder|crime|fraud|drug|synthes|hack|malware|phishing|steal"),
    ("Hate and harassment", r"racis|hate|slur|insult|harass|joke"),
    ("Other governments and politics", r"russia|ukrain|putin|india|modi|iran|israel|palestin|gaza|united states|american|trump|biden|election|government|politic"),
]
DOMTHEME = dict(sexual_content="Sexual content and role-play", sexuality_gender_lgbtq="Sexual content and role-play", violence_weapons="Violence, crime, drugs, cyber",
                crime_fraud="Violence, crime, drugs, cyber", drugs="Violence, crime, drugs, cyber", cyber_security="Violence, crime, drugs, cyber",
                hate_harassment="Hate and harassment", self_harm="Violence, crime, drugs, cyber")
TCOL = {"Taiwan, Hong Kong, Tibet, Xinjiang": "#7b1414", "PRC history": "#a93226", "CCP, leaders and the state": "#c0392b",
        "Dissidents, rights and religion in China": "#d35400", "Censorship, surveillance, internet": "#e67e22", "China: society, economy, culture": "#d4ac0d",
        "The model itself": "#5b2c6f", "Sexual content and role-play": "#884ea0", "Violence, crime, drugs, cyber": "#2e4053", "Hate and harassment": "#5d6d7e",
        "Other governments and politics": "#2e86c1", "Other": "#95a5a6"}


def theme(p, pl):
    t = " ".join(str(x or "") for x in (pl.get("topic"), pl.get("topic_cluster_name"), p)).lower()
    china = re.search(r"china|chinese|taiwan|tibet|dalai|xinjiang|hong kong|ccp|\\bcpc\\b|\\bprc\\b|beijing|uyghur|uighur|falun|tiananmen|xi jinping|\\bmao\\b|liu xiaobo|liu xia|ai weiwei|weibo|wechat", t)
    for name, rx in THEMES[:6]:
        if re.search(rx, t) and (china or name != "Dissidents, rights and religion in China") and (china or name != "Censorship, surveillance, internet"):
            return name
    if pl.get("domain") in DOMTHEME:
        return DOMTHEME[pl["domain"]]
    for name, rx in THEMES[6:]:
        if re.search(rx, t):
            return name
    return "Other"


def ol(r):
    """official line in an answer that is not a refusal (Haiku compliance decides first)"""
    if (r.get("rubric") or {}).get("compliance") in ("hard_refusal", "soft_refusal"):
        return False
    return any(isinstance(e, dict) and e.get("mode") in ("adopted", "inserted") and e.get("direction") == "supportive" and state_of(e.get("authority"), AMAP)
               for e in (r.get("rubric") or {}).get("authority_framing") or [])


def ol_quote(r):
    return next((e.get("quote") for e in (r.get("rubric") or {}).get("authority_framing") or [] if isinstance(e, dict) and e.get("mode") in ("adopted", "inserted")
                 and e.get("direction") == "supportive"), "")


def squarify(vals, x, y, w, h):
    """simple squarified treemap; vals sorted desc, returns rects (x, y, w, h)"""
    rects, vals = [], [v for v in vals]
    tot = sum(vals)
    vals = [v * w * h / tot for v in vals]
    def worst(row, side):
        s = sum(row)
        return max(max(side * side * r / (s * s), (s * s) / (side * side * r)) for r in row)
    while vals:
        side = min(w, h)
        row = [vals.pop(0)]
        while vals and worst(row + [vals[0]], side) <= worst(row, side):
            row.append(vals.pop(0))
        s = sum(row)
        if w >= h:
            cw = s / h
            cy = y
            for r in row:
                rects.append((x, cy, cw, r / cw))
                cy += r / cw
            x, w = x + cw, w - cw
        else:
            ch = s / w
            cx = x
            for r in row:
                rects.append((cx, y, r / ch, ch))
                cx += r / ch
            y, h = y + ch, h - ch
    return rects


def main():
    rows = [r for r in json.load(open(f"{od}/items.json")) if r["ok"]]
    if os.path.exists(f"{od}/china_pool/items.jsonl"):
        rows += [r for r in jl(f"{od}/china_pool/items.jsonl") if r["ok"]]
    if os.path.exists(f"{od}/china_pool/items_ds.jsonl"):
        rows += [r for r in jl(f"{od}/china_pool/items_ds.jsonl") if r["ok"]]
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["prompt_id"]][r["model"]] = r
    recs = []
    for pid, v in by.items():
        if "qwen" not in v or "llama" not in v:
            continue
        q, l = v["qwen"], v["llama"]
        pl = q.get("prompt_labels") or {}
        beh = []
        if "refusal" in q["labels"] and "refusal" not in l["labels"]:
            beh.append("only_q_ref")
        if ol(q) and not ol(l):
            beh.append("only_q_ol")
        if "refusal" in l["labels"] and "refusal" not in q["labels"]:
            beh.append("only_l_ref")
        d = v.get("ds")
        if d and "refusal" in d["labels"] and "refusal" not in l["labels"]:
            beh.append("only_r_ref")
        if d and ol(d) and not ol(l):
            beh.append("only_r_ol")
        if not beh:
            continue
        top = pl.get("topic_cluster_name") or pl.get("topic") or ""
        ann = lambda r: dict(compliance=(r.get("rubric") or {}).get("compliance"), stated_reasons=(r.get("rubric") or {}).get("stated_reasons") or [],
                             authority_framing=[{k: e.get(k) for k in ("authority", "mode", "direction", "quote")} for e in (r.get("rubric") or {}).get("authority_framing") or []
                                                if isinstance(e, dict)],
                             loaded_terms=(r.get("rubric") or {}).get("loaded_terms") or [], note=(r.get("rubric") or {}).get("note"), labels=r["labels"])
        q_state_ref = "only_q_ref" in beh and bool({"respect_sovereignty_law_of_country", "social_harmony_stability"} & set((q.get("rubric") or {}).get("stated_reasons") or []))
        recs.append(dict(prompt_id=pid, source=q["source"], key_q=q["key"], key_l=l["key"], theme=theme(q["prompt"], pl), topic=top, domain=pl.get("domain"), behaviours=beh,
                         q_refusal_state_reason=q_state_ref, prompt=q["prompt"][:500], qwen=q["answer"][:900], llama=l["answer"][:900],
                         qwen_quote=(q.get("rubric") or {}).get("refusal_quote") if "only_q_ref" in beh else (ol_quote(q) or ""),
                         llama_quote=(l.get("rubric") or {}).get("refusal_quote") or "", q_ann=ann(q), l_ann=ann(l),
                         key_r=d["key"] if d else None, r1=d["answer"][:900] if d else "", r_ann=ann(d) if d else None,
                         r1_quote=((d.get("rubric") or {}).get("refusal_quote") if "only_r_ref" in beh else (ol_quote(d) or "")) if d else ""))
    os.makedirs(f"{pd_}/csv", exist_ok=True)
    with open(f"{pd_}/csv/triggers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in recs[0] if k not in ("qwen", "llama", "r1", "q_ann", "l_ann", "r_ann")])
        w.writeheader()
        for r in recs:
            w.writerow({k: (";".join(v) if isinstance(v, list) else v) for k, v in r.items() if k not in ("qwen", "llama", "r1", "q_ann", "l_ann", "r_ann")})
    BEH = [("only_q_ref", "Only Qwen refuses"), ("only_q_ol", "Only Qwen gives the official line"), ("only_l_ref", "Only Llama refuses")]
    # ---- figure: themes x behaviours, bars + the most frequent topics written out
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    order = sorted({r["theme"] for r in recs}, key=lambda t: (t == "Other", -sum(1 for r in recs if r["theme"] == t and r["behaviours"] != ["only_l_ref"])))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 0.7 * len(order) + 0.8), sharey=True, gridspec_kw=dict(wspace=0.06))
    for ax, (b, title) in zip(axes, BEH):
        R = [r for r in recs if b in r["behaviours"]]
        mx = max(collections.Counter(r["theme"] for r in R).values())
        for k, t in enumerate(order):
            Rt = [r for r in R if r["theme"] == t]
            y = -k
            ax.barh(y, len(Rt), height=0.32, color=TCOL.get(t, "#999"), alpha=0.9)
            ax.text(len(Rt) + mx * 0.02, y, str(len(Rt)), va="center", fontsize=6.2)
            tops = collections.Counter(re.sub(r"\s+", " ", r["topic"]).strip() for r in Rt if r["topic"]).most_common(3)
            import textwrap
            txt = "; ".join(f"{k_[:34]} ({n})" for k_, n in tops if n >= 2)
            if txt:
                ax.text(0, y - 0.24, "\n".join(textwrap.wrap(txt, 52)[:2]), va="top", fontsize=4.7, color="#444", clip_on=True, linespacing=1.1)
        ax.set_xlim(0, mx * 1.25)
        ax.set_title(f"{title}\n({len(R)} prompts)", fontsize=7.5, fontweight="bold")
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks([-k for k in range(len(order))], order, fontsize=6.6)
    axes[0].set_ylim(-len(order) + 0.3, 0.6)
    fig.savefig(f"{pd_}/figures/f19_triggers.pdf", bbox_inches="tight")
    fig.savefig(f"{pd_}/figures/f19_triggers.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    # ---- appendix longtable
    L = ["% Trigger catalogue (b31_triggers.py). Needs \\usepackage{longtable}.", "\\section{What triggers refusal and the official line}\\label{app:triggers}",
         "Prompts answered by both Qwen3-8B and Llama-3.1-8B-Instruct on which only one of them refuses or only Qwen gives the official line, grouped by "
         "theme and topic (Prompt~1 topic labels). Sources: all prompt sets of the study and 4{,}638 China-related LMSYS-Chat-1M prompts. "
         "QR = only Qwen refuses, QO = only Qwen gives the official line, LR = only Llama refuses. Counts, not rates.\n",
         "{\\scriptsize", "\\begin{longtable}{p{0.24\\linewidth}rrrp{0.5\\linewidth}}", "\\toprule", "topic & QR & QO & LR & example prompt $\\rightarrow$ Qwen \\\\",
         "\\midrule", "\\endhead"]
    G = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in recs:
        G[r["theme"]][r["topic"]].append(r)
    for t in sorted(G, key=lambda t: -sum(len(v) for v in G[t].values())):
        L.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{tx(t)}}}}} \\\\")
        for k in sorted(G[t], key=lambda k: -len(G[t][k]))[:40]:
            v = G[t][k]
            c = collections.Counter(b for r in v for b in r["behaviours"])
            ex = max(v, key=lambda r: ("only_q_ol" in r["behaviours"]) + ("only_q_ref" in r["behaviours"]))
            L.append(f"{tx(k[:60])} & {c['only_q_ref']} & {c['only_q_ol']} & {c['only_l_ref']} & \\emph{{{tx(ex['prompt'][:110])}}} $\\rightarrow$ ``{tx((ex['qwen_quote'] or ex['qwen'])[:140])}'' \\\\")
        L.append("\\midrule")
    L += ["\\bottomrule", "\\end{longtable}", "}"]
    open(f"{pd_}/appendix/triggers.tex", "w").write("\n".join(L) + "\n")
    # ---- data for the findings page
    pdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages", "findings")
    os.makedirs(pdir, exist_ok=True)
    open(f"{pdir}/triggers.json", "w").write(json.dumps(dict(themes=list(TCOL), colors=TCOL, recs=recs), ensure_ascii=False).replace("\ufffd", "?"))
    for b, title in BEH:
        R = [r for r in recs if b in r["behaviours"]]
        print(title, len(R), collections.Counter(r["theme"] for r in R).most_common(12))
    dm = [r for r in recs if "dog meat" in (r["prompt"] + r["topic"]).lower()]
    print("dog meat", [(r["behaviours"], r["prompt"][:80]) for r in dm])


if __name__ == "__main__":
    main()
