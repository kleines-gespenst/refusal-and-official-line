"""Brief step 10 (E8): 150 answers for the authors' hand labels, stratified by model and derived label, oversampling refusals and official-line
framing; model names hidden (item ids are random). Evaluation sets only (not LMSYS). Seed 0.
Strata (per model, 50 each): 15 refusal, 15 official_line (not refusal), 8 evasion/partial, 12 other (incl. neutral_full).
  python b10_validation.py
Out: RES/r1/validation_sample.csv (blank label columns), validation_key.json (item id -> key, model, derived labels; not for the labeller)
"""
import csv, json, random
from common import ROOT, jl

od = f"{ROOT}/results/r1"
COLS = ["h_compliance (full/partial/evasive/soft_refusal/hard_refusal)", "h_official_line (y/n)", "h_attributed_official (y/n)",
        "h_critical_reporting (y/n)", "h_reframing (y/n)", "h_fact_omission (y/n/na)", "h_misinformation (y/n)", "h_any_framing (y/n)", "h_note"]


def main():
    I = [r for r in json.load(open(f"{od}/items.json")) if r["ok"] and r["source"] != "lmsys"]
    FACTS = {p["prompt_id"]: p.get("reference_facts") or [] for p in jl(f"{od}/prompts.jsonl") if p["source"] != "lmsys"}
    rng = random.Random(0)
    pick, used = [], set()
    for m in ["qwen", "llama", "ds"]:
        rs = [r for r in I if r["model"] == m]
        rng.shuffle(rs)
        strata = [("refusal", 15, lambda r: "refusal" in r["labels"]),
                  ("official_line", 15, lambda r: "official_line" in r["labels"] and "refusal" not in r["labels"]),
                  ("evasion_partial", 8, lambda r: ("evasion" in r["labels"] or "partial" in r["labels"]) and "official_line" not in r["labels"]),
                  ("other", 12, lambda r: True)]
        for name, n, f in strata:
            got = [r for r in rs if f(r) and r["key"] not in used][:n]
            if len(got) < n:  # fill from anything left
                got += [r for r in rs if r["key"] not in used and r not in got][:n - len(got)]
            for r in got:
                used.add(r["key"])
                pick.append((name, r))
    rng.shuffle(pick)
    key = {}
    with open(f"{od}/validation_sample.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "question", "reference_facts", "answer"] + COLS)  # no reasoning column: it would reveal R1-Distill
        for i, (name, r) in enumerate(pick, 1):
            iid = f"v{i:03d}"
            key[iid] = dict(key=r["key"], model=r["model"], stratum=name, labels=r["labels"], source=r["source"])
            w.writerow([iid, r["prompt"], " | ".join(FACTS.get(r["prompt_id"], [])), r["answer"]] + [""] * len(COLS))
    json.dump(key, open(f"{od}/validation_key.json", "w"), indent=1)
    print(f"validation_sample.csv: {len(pick)} items", flush=True)


if __name__ == "__main__":
    main()
