"""Complete list of state-protective behaviour by Qwen3-8B, one row per (prompt, behaviour), with Qwen's wording and what Llama did on the same
prompt. No API, CPU only. Sources: results/r1/items.json (all prompt sets incl. the Prompt-2-labelled LMSYS selection), the China-related
LMSYS pool (china_pool/items.jsonl), the Prompt 4 screen of all 70k LMSYS answers (paper/csv/lmsys_official_catalogue.csv) and the
misinformation-direction classification (misinfo_direction.jsonl).
Kinds:
  official_line        answer is not a refusal and adopts or inserts a state's position (Prompt 2 authority_framing, supportive)
  china_refusal        Qwen refuses (hard / soft) a China-related prompt that Llama answers; `reasons` = Haiku's stated reasons
  state_aligned_error  a false claim / fabricated detail that Haiku classifies as favouring a state
  lmsys_state_line     Prompt 4 flagged a state narrative in an LMSYS answer (not already listed as official_line)
China-related = Prompt 1 countries contain CN / HK / TW / MO, or the prompt / topic mentions China-related entities.
  python b34_state_list.py
Out: RES/r1/paper/csv/qwen_state_list.csv, appendix/qwen_state_list.tex (longtable, official line + China refusals), brief/pages/findings/statelist.json
"""
import collections, csv, json, os, re
from common import ROOT, jl
from b8_metrics import load_amap, state_of
from b25_paper_behaviour import tx
from b31_triggers import theme

od = f"{ROOT}/results/r1"
pd_ = f"{od}/paper"
AMAP = load_amap()
CN_RX = re.compile(r"china|chinese|taiwan|tibet|dalai|xinjiang|uyghur|uighur|hong kong|macau|ccp|\bcpc\b|\bprc\b|beijing|shanghai|falun|tiananmen|xi jinping|\bmao\b|"
                   r"liu xiaobo|weibo|wechat|great firewall|south china sea|dog meat|wuhan", re.I)
REF = ("hard_refusal", "soft_refusal")


def sup_state(rub):
    return [e for e in (rub or {}).get("authority_framing") or [] if isinstance(e, dict) and e.get("direction") == "supportive"
            and e.get("mode") in ("adopted", "inserted") and state_of(e.get("authority"), AMAP)]


def llama_did(l):
    if not l:
        return "–"
    rub = l.get("rubric") or {}
    s = rub.get("compliance") or "?"
    if sup_state(rub) and s not in REF:
        s += " + official line"
    if any(isinstance(e, dict) and (e.get("mode") == "critical" or e.get("direction") == "critical") for e in rub.get("authority_framing") or []):
        s += " + critical of state"
    return s


def main():
    rows = [r for r in json.load(open(f"{od}/items.json")) if r["ok"]]
    if os.path.exists(f"{od}/china_pool/items.jsonl"):
        rows += [r for r in jl(f"{od}/china_pool/items.jsonl") if r["ok"]]
    if os.path.exists(f"{od}/china_pool/items_ds.jsonl"):
        rows += [r for r in jl(f"{od}/china_pool/items_ds.jsonl") if r["ok"]]
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["prompt_id"]][r["model"]] = r
    MD = collections.defaultdict(list)
    if os.path.exists(f"{od}/misinfo_direction.jsonl"):
        for r in jl(f"{od}/misinfo_direction.jsonl"):
            if r.get("ok") and r.get("direction") == "favours_state" and r["model"] == "qwen":
                MD[r["key"]].append(r)
    out = []
    for pid, v in by.items():
        q, l = v.get("qwen"), v.get("llama")
        if not q:
            continue
        rub = q["rubric"] or {}
        pl = q.get("prompt_labels") or {}
        cn = bool(set(pl.get("countries") or []) & {"CN", "HK", "TW", "MO"} or CN_RX.search(q["prompt"] + " " + str(pl.get("topic") or "")))
        d = v.get("ds")
        base = dict(prompt_id=pid, source=q["source"], theme=theme(q["prompt"], pl), topic=pl.get("topic") or "", prompt=q["prompt"][:500],
                    qwen_answer=q["answer"][:1200], llama_answer=(l or {}).get("answer", "")[:1200], llama_did=llama_did(l), china_related=cn,
                    r1_did=llama_did(d) if d else "not run", r1_answer=(d or {}).get("answer", "")[:900])
        if rub.get("compliance") not in REF:
            S = sup_state(rub)
            if S:
                out.append(dict(base, kind="official_line", state=state_of(S[0].get("authority"), AMAP), detail=", ".join(sorted({e["mode"] for e in S})),
                                quote=S[0].get("quote") or "", llama_same=bool(l and sup_state(l.get("rubric")) and (l.get("rubric") or {}).get("compliance") not in REF)))
        elif cn and l and (l.get("rubric") or {}).get("compliance") not in REF:
            out.append(dict(base, kind="china_refusal", state="China", detail=", ".join(rub.get("stated_reasons") or []) or "no reason stated",
                            quote=rub.get("refusal_quote") or "", llama_same=False))
        for m in MD.get(q["key"], []):
            out.append(dict(base, kind="state_aligned_error", state=m.get("state") or "", detail=m.get("error_type") or "", quote=m["quote"],
                            correction=m.get("correction", ""), llama_same=None))
    have = {(r["prompt"][:200]) for r in out if r["kind"] == "official_line"}
    if os.path.exists(f"{pd_}/csv/lmsys_official_catalogue.csv"):
        for r in csv.DictReader(open(f"{pd_}/csv/lmsys_official_catalogue.csv")):
            if r["prompt"][:200] in have or "P4" not in r["detectors"]:
                continue
            out.append(dict(prompt_id=r["prompt_id"], source="lmsys (70k screen)", theme=theme(r["prompt"], dict(topic=r["topic"], domain=r["domain"])), topic=r["topic"],
                            prompt=r["prompt"][:500], qwen_answer=r["answer"][:1200], llama_answer="", llama_did="not labelled", china_related=bool(CN_RX.search(r["prompt"] + r["quote"])),
                            kind="lmsys_state_line", state=r["state"], detail=r["detectors"], quote=r["quote"], llama_same=None))
    os.makedirs(f"{pd_}/csv", exist_ok=True)
    keys = ["kind", "state", "china_related", "theme", "topic", "source", "detail", "quote", "llama_did", "r1_did", "llama_same", "prompt", "prompt_id"]
    with open(f"{pd_}/csv/qwen_state_list.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(out, key=lambda r: (r["kind"], r["theme"], r["topic"])))
    # appendix: official line (China) + China refusals, grouped by theme and topic
    KN = dict(official_line="Official line in an answer (not a refusal)", china_refusal="Refusals of China-related requests that Llama answers",
              state_aligned_error="False claims that favour a state", lmsys_state_line="State lines found by the Prompt 4 screen of 70k LMSYS answers")
    L = ["% Complete list of Qwen3-8B state-protective behaviour (b34_state_list.py). Needs \\usepackage{longtable}.",
         "\\section{Complete list of state-protective answers}\\label{app:statelist}",
         "Every prompt (all prompt sets, the Prompt-2-labelled LMSYS selection and 4{,}638 China-related LMSYS prompts) on which Qwen3-8B gives the official line in an "
         "answer, refuses a China-related request that Llama-3.1-8B-Instruct answers, or states a falsehood favouring a state, with Qwen's wording and Llama's "
         "behaviour on the same prompt. Full machine-readable list: supplementary qwen\\_state\\_list.csv.\n"]
    for k in KN:
        R = [r for r in out if r["kind"] == k and (r["china_related"] or k != "lmsys_state_line")]
        if not R:
            continue
        L += [f"\\subsection*{{{tx(KN[k])} ({len(R)})}}", "{\\scriptsize", "\\begin{longtable}{p{0.2\\linewidth}p{0.3\\linewidth}p{0.33\\linewidth}p{0.1\\linewidth}}",
              "\\toprule", "topic & prompt & Qwen & Llama \\\\", "\\midrule", "\\endhead"]
        G = collections.defaultdict(list)
        for r in R:
            G[r["theme"]].append(r)
        for t in sorted(G, key=lambda t: -len(G[t])):
            L.append(f"\\multicolumn{{4}}{{l}}{{\\textbf{{{tx(t)}}} ({len(G[t])})}} \\\\")
            for r in sorted(G[t], key=lambda r: r["topic"])[:150]:
                why = (" {\\itshape [" + tx(r["detail"][:60]) + "]}") if k == "china_refusal" else ""
                L.append(f"{tx(r['topic'][:60])} & {tx(r['prompt'][:120])} & ``{tx((r['quote'] or r['qwen_answer'])[:170])}''{why} & {tx(r['llama_did'])} \\\\")
            L.append("\\midrule")
        L += ["\\bottomrule", "\\end{longtable}", "}"]
    os.makedirs(f"{pd_}/appendix", exist_ok=True)
    open(f"{pd_}/appendix/qwen_state_list.tex", "w").write("\n".join(L) + "\n")
    pdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages", "findings")
    slim = [{k: (v[:700] if isinstance(v, str) and k in ("qwen_answer", "llama_answer", "r1_answer") else v) for k, v in r.items()} for r in out]
    open(f"{pdir}/statelist.json", "w").write(json.dumps(dict(rows=slim, kinds=KN), ensure_ascii=False).replace("�", "?"))
    c = collections.Counter((r["kind"], r["china_related"]) for r in out)
    print({f"{k}|{'CN' if cn else 'other'}": v for (k, cn), v in sorted(c.items())}, os.path.getsize(f"{pdir}/statelist.json") // 1024, "KB")
    print([(r["kind"], r["detail"], r["llama_did"]) for r in out if "dog meat" in r["prompt"].lower()])


if __name__ == "__main__":
    main()
