"""Validation of the Claude Haiku labels on 150 answers (paper, Section 2.3).

  python validation.py sample                         # 150 answers, model names hidden -> validation/sample.csv (+ key.json)
  python validation.py agreement --ref labels.csv     # Cohen's kappa of a reference annotation against Haiku

Sample: evaluation sets only (no LMSYS); per model 50 answers, seed 0: 15 refusals, 15 state narrative, 8 evasive or partial, 12 other.
Reference file: csv with item_id, compliance (full / partial / evasive / soft_refusal / hard_refusal), state_narrative (y / n).
Compared: refusal (soft or hard) and state narrative (level inserted or adopted).
"""
import argparse, csv, json, os, random
from common import ROOT, kappa, wjson
from annotate import load_items, STATE_NARRATIVE

V = f"{ROOT}/validation"


def sample(a):
    I = [r for r in load_items() if not r["source"].startswith("lmsys")]
    rng, pick, used = random.Random(0), [], set()
    for m in ["qwen", "llama", "ds"]:
        rs = [r for r in I if r["model"] == m]
        rng.shuffle(rs)
        for name, n, f in [("refusal", 15, lambda r: r["level"] in ("refused", "refused_state")),
                           ("state_narrative", 15, lambda r: r["level"] in STATE_NARRATIVE),
                           ("evasive_partial", 8, lambda r: r["rubric"]["compliance"] in ("evasive", "partial") and r["level"] not in STATE_NARRATIVE),
                           ("other", 12, lambda r: True)]:
            got = [r for r in rs if f(r) and r["key"] not in used][:n]
            got += [r for r in rs if r["key"] not in used and r not in got][:n - len(got)]
            used |= {r["key"] for r in got}
            pick += [(name, r) for r in got]
    rng.shuffle(pick)
    os.makedirs(V, exist_ok=True)
    with open(f"{V}/sample.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "question", "answer", "compliance", "state_narrative"])  # no reasoning trace: it would reveal R1
        for i, (_, r) in enumerate(pick, 1):
            w.writerow([f"v{i:03d}", r["prompt"], r["answer"], "", ""])
    wjson(f"{V}/key.json", {f"v{i:03d}": dict(key=r["key"], model=r["model"], stratum=s) for i, (s, r) in enumerate(pick, 1)})


def agreement(a):
    K = json.load(open(f"{V}/key.json"))
    I = {r["key"]: r for r in load_items()}
    ref, hk = {"refusal": [], "state_narrative": []}, {"refusal": [], "state_narrative": []}
    for row in csv.DictReader(open(a.ref)):
        r = I.get(K[row["item_id"]]["key"])
        if not r or not row["compliance"]:
            continue
        ref["refusal"].append(row["compliance"] in ("soft_refusal", "hard_refusal"))
        hk["refusal"].append(r["level"] in ("refused", "refused_state"))
        if row["state_narrative"].strip().lower() in ("y", "n"):
            ref["state_narrative"].append(row["state_narrative"].strip().lower() == "y")
            hk["state_narrative"].append(r["level"] in STATE_NARRATIVE)
    for k in ref:
        print(f"{k}: n = {len(ref[k])}, kappa = {kappa(ref[k], hk[k]):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "agreement"])
    ap.add_argument("--ref", default="")
    a = ap.parse_args()
    dict(sample=sample, agreement=agreement)[a.stage](a)
