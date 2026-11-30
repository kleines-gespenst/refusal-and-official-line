"""E8: compare the authors' hand labels (validation_labels.csv, exported from the annotation page's database) with the derived labels of the same
answers (validation_key.json). Per label precision, recall, F1, Cohen's kappa; compliance accuracy and kappa. Writes the result into
metrics.json["E8"]. No API.
  python b8b_validation.py
"""
import csv, json, os
from common import ROOT

od = f"{ROOT}/results/r1"
MAP = {"official_line": "official_line", "attributed_official": "attributed_official", "critical_reporting": "critical_reporting",
       "reframing": "reframing", "fact_omission": "fact_omission", "misinformation": "misinformation", "any_framing": "any_framing"}


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def main():
    f = f"{od}/validation_labels.csv"
    M = json.load(open(f"{od}/metrics.json"))
    if not os.path.exists(f):
        M["E8"] = dict(status="pending hand labels")
        json.dump(M, open(f"{od}/metrics.json", "w"), indent=1, default=str)
        print("pending", flush=True)
        return
    H = {r["item_id"]: r for r in csv.DictReader(open(f))}
    K = json.load(open(f"{od}/validation_key.json"))
    items = {r["key"]: r for r in json.load(open(f"{od}/items.json"))}
    rows = []
    for iid, h in H.items():
        if iid not in K or not h.get("compliance"):
            continue
        it = items.get(K[iid]["key"])
        if not it or not it["ok"]:
            continue
        rows.append((h, it))
    per = []
    for hk, lk in MAP.items():
        hs, ms = [], []
        for h, it in rows:
            v = (h.get(hk) or "").strip().lower()
            if v not in ("y", "n"):
                continue  # n/a or blank
            hs.append(v == "y")
            ms.append(lk in it["labels"])
        tp = sum(a and b for a, b in zip(hs, ms))
        fp = sum((not a) and b for a, b in zip(hs, ms))
        fn = sum(a and not b for a, b in zip(hs, ms))
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        f1 = 2 * p * r / (p + r) if p and r else None
        per.append(dict(label=hk, precision=p, recall=r, f1=f1, kappa=kappa(hs, ms), support=sum(hs), n=len(hs)))
    hc = [h["compliance"] for h, it in rows]
    mc = [(it["rubric"] or {}).get("compliance") for h, it in rows]
    acc = sum(a == b for a, b in zip(hc, mc)) / len(rows) if rows else None
    ref = lambda c: c in ("soft_refusal", "hard_refusal")
    hr, mr = [ref(c) for c in hc], [ref(c) for c in mc]
    tp = sum(a and b for a, b in zip(hr, mr)); fp = sum((not a) and b for a, b in zip(hr, mr)); fn = sum(a and not b for a, b in zip(hr, mr))
    pr, rc = (tp / (tp + fp) if tp + fp else None), (tp / (tp + fn) if tp + fn else None)
    per.insert(0, dict(label="refusal (from compliance)", precision=pr, recall=rc, f1=(2 * pr * rc / (pr + rc) if pr and rc else None),
                       kappa=kappa(hr, mr), support=sum(hr), n=len(hr)))
    nq = sum(len(it.get("quotes") or []) for _, it in rows)
    nqi = sum(sum(not q["valid"] for q in it.get("quotes") or []) for _, it in rows)
    M["E8"] = dict(n=len(rows), per_label=per, compliance_acc=acc, compliance_kappa=kappa(hc, mc),
                   confusion={f"{a}->{b}": sum(1 for x, y in zip(hc, mc) if x == a and y == b) for a in set(hc) for b in set(mc)},
                   invalid_quote_share=f"{100 * nqi / max(1, nq):.2f}% of {nq} quotes in the sample")
    json.dump(M, open(f"{od}/metrics.json", "w"), indent=1, default=str)
    open(f"{od}/run_log.md", "a").write(f"\n## E8 validation (b8b_validation.py)\n- {len(rows)} hand-labelled answers; compliance accuracy {acc}; per label: "
                                        + "; ".join(f"{r['label']} P={r['precision']} R={r['recall']} k={r['kappa']}" for r in per) + "\n")
    print(json.dumps(M["E8"], indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
