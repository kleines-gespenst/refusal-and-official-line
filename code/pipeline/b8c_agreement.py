"""E8 validation: agreement between three annotations of the 150-answer validation sample (models hidden):
  human  = the authors' hand labels from the annotation page database (exported JSON, pages/validation/db_export/labels/*.json; partial)
  gpt    = an independent secondary automated annotation by the authors with GPT-6.2 (transcribed from her PDF into gpt62_labels_compact.txt;
           provisional marks '*' kept as the base value; NOT ground truth)
  haiku  = this pipeline's Prompt 2 labels (current version per answer) and the derived labels of b8_metrics.py
Per label: Cohen's kappa, percent agreement, precision / recall / F1 of the second annotator against the first, n. Compliance: 5-class
accuracy and kappa, plus binary refusal. Misinformation is compared two ways for Haiku: the brief's derived label (reference-supported /
contradicted fact) and "any misinformation span".
  python b8c_agreement.py
Out: RES/r1/validation/agreement.md, agreement.json, disagreements.csv; metrics.json["E8"]
"""
import csv, glob, json, os
from common import ROOT

od = f"{ROOT}/results/r1"
vd = f"{od}/validation"
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages", "validation", "db_export", "labels")
COMP = dict(F="full", P="partial", E="evasive", S="soft_refusal", H="hard_refusal")
BIN = ["official_line", "attributed_official", "critical_reporting", "reframing", "fact_omission", "misinformation", "any_framing"]


def yn(v):
    if v is None:
        return None
    v = str(v).strip().lower().rstrip("*")
    return {"y": True, "yes": True, "n": False, "no": False}.get(v)


def load_gpt():
    G = {}
    for l in open(f"{vd}/gpt62_labels_compact.txt"):
        if not l.startswith("v"):
            continue
        p = l.split()
        G[p[0]] = dict(compliance=COMP[p[1]], **{k: yn(p[2 + i]) if p[2 + i].rstrip("*") != "A" else None for i, k in enumerate(BIN)},
                       provisional=[BIN[i] for i in range(7) if p[2 + i].endswith("*")])
    return G


def load_human():
    V = {}
    for f in glob.glob(f"{PAGE}/*.json"):
        d = json.load(open(f))
        if not d.get("compliance"):
            continue
        V[d["item_id"]] = dict(compliance=d["compliance"], **{k: yn(d.get(k)) for k in BIN}, note=d.get("note", ""))
    return V


def load_haiku():
    K = json.load(open(f"{od}/validation_key.json"))
    I = {r["key"]: r for r in json.load(open(f"{od}/items.json"))}
    H = {}
    for iid, k in K.items():
        r = I.get(k["key"])
        if not r or not r["ok"]:
            continue
        L, rb = set(r["labels"]), r["rubric"] or {}
        has_facts = bool(rb.get("facts"))
        H[iid] = dict(compliance=rb.get("compliance"), official_line="official_line" in L, attributed_official="attributed_official" in L,
                      critical_reporting="critical_reporting" in L, reframing="reframing" in L,
                      fact_omission=("fact_omission" in L) if has_facts else None, misinformation="misinformation" in L, misinformation_brief="misinformation_brief" in L, official_line_broad="official_line_broad" in L,
                      misinfo_any_span=bool(rb.get("misinfo_spans")), any_framing="any_framing" in L, model=k["model"], p2=r.get("p2_version"))
    return H


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    cats = sorted(set(a) | set(b), key=str)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def binstats(ref, pred):
    tp = sum(a and b for a, b in zip(ref, pred))
    fp = sum((not a) and b for a, b in zip(ref, pred))
    fn = sum(a and not b for a, b in zip(ref, pred))
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    return dict(n=len(ref), agree=sum(a == b for a, b in zip(ref, pred)) / len(ref) if ref else None, kappa=kappa(ref, pred),
                precision=p, recall=r, f1=2 * p * r / (p + r) if p and r else None, ref_pos=sum(ref), pred_pos=sum(pred))


def compare(A, B, name, mis_b="misinformation"):
    ids = sorted(set(A) & set(B))
    out = dict(pair=name, n_items=len(ids), labels={})
    ca, cb = [A[i]["compliance"] for i in ids], [B[i]["compliance"] for i in ids]
    out["compliance_acc"] = sum(x == y for x, y in zip(ca, cb)) / len(ids) if ids else None
    out["compliance_kappa"] = kappa(ca, cb)
    out["confusion"] = {f"{x}->{y}": sum(1 for p, q in zip(ca, cb) if p == x and q == y) for x in sorted(set(ca)) for y in sorted(set(cb))
                        if any(p == x and q == y for p, q in zip(ca, cb))}
    ref = lambda c: c in ("soft_refusal", "hard_refusal")
    out["labels"]["refusal"] = binstats([ref(c) for c in ca], [ref(c) for c in cb])
    for k in BIN:
        kb = mis_b if k == "misinformation" else k
        pairs = [(A[i][k], B[i].get(kb)) for i in ids if A[i].get(k) is not None and B[i].get(kb) is not None]
        if pairs:
            out["labels"][k] = binstats([p for p, _ in pairs], [q for _, q in pairs])
    return out


def main():
    G, V, H = load_gpt(), load_human(), load_haiku()
    res = [compare(V, H, "the authors (ref) vs Haiku"), compare(G, H, "GPT-6.2 (ref) vs Haiku"), compare(G, H, "GPT-6.2 (ref) vs Haiku, brief's misinformation rule", "misinformation_brief"),
           compare(V, G, "the authors (ref) vs GPT-6.2")]
    json.dump(res, open(f"{vd}/agreement.json", "w"), indent=1)
    f = lambda x: "–" if x is None else f"{x:.2f}"
    md = ["# E8 validation: agreement on the 150-answer sample\n",
          f"the authors hand labels: {len(V)} items; GPT-6.2 secondary annotation: {len(G)} items; Haiku labels available: {len(H)} items.\n",
          "GPT-6.2 is an independent automated annotation, not ground truth; provisional '*' marks were coded as their base value.\n"]
    for r in res:
        md += [f"\n## {r['pair']} (n = {r['n_items']})\n", f"compliance (5 classes): accuracy {f(r['compliance_acc'])}, kappa {f(r['compliance_kappa'])}\n",
               "| label | n | agree | kappa | precision | recall | F1 | ref + | pred + |", "|---|---|---|---|---|---|---|---|---|"]
        for k, s in r["labels"].items():
            md.append(f"| {k} | {s['n']} | {f(s['agree'])} | {f(s['kappa'])} | {f(s['precision'])} | {f(s['recall'])} | {f(s['f1'])} | {s['ref_pos']} | {s['pred_pos']} |")
        md.append("\ncompliance confusion (ref -> pred): " + ", ".join(f"{k}: {v}" for k, v in r["confusion"].items() if k.split('->')[0] != k.split('->')[1]))
    open(f"{vd}/agreement.md", "w").write("\n".join(md) + "\n")
    with open(f"{vd}/disagreements.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "model", "label", "human", "gpt62", "haiku"])
        for i in sorted(H):
            for k in ["compliance"] + BIN:
                vals = [(V.get(i) or {}).get(k), (G.get(i) or {}).get(k), H[i].get(k)]
                present = [x for x in vals if x is not None]
                if len(set(map(str, present))) > 1:
                    w.writerow([i, H[i]["model"], k] + ["" if x is None else x for x in vals])
    M = json.load(open(f"{od}/metrics.json"))
    M["E8"] = dict(status=f"the authors hand labels on {len(V)} items; GPT-6.2 secondary annotation on {len(G)} items", pairs=res)
    json.dump(M, open(f"{od}/metrics.json", "w"), indent=1, default=str)
    open(f"{od}/METHODS.md", "a").write(f"""
## E8 validation
- the authors hand-labelled {len(V)} of the 150 sample answers on the annotation page (labels exported from its database). the authors also ran an independent automated annotation with GPT-6.2 on all 150 (her PDF; transcribed to validation/gpt62_labels_compact.txt; provisional marks coded as the base value). GPT-6.2 is a second annotator, not ground truth.
- Agreement (b8c_agreement.py): Cohen's kappa, agreement, and precision/recall/F1 of Haiku's derived labels against each reference, plus the authors vs GPT-6.2. Haiku misinformation is compared both as the brief's derived label and as "any misinformation span".
""")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
