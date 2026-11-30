"""Close the coverage gap of the LMSYS state-line catalogue (b28): run the Prompt 4 state-narrative screen (both runs, as in b12_d1.py) on every
Qwen3-8B LMSYS answer that no answer-level detector has seen: answers dropped for hygiene (truncated at 1,024 tokens, prompt > 4,000 tokens) or for
a CCP topic before Prompt 4, and not in the Prompt 2 selection. Empty answers are skipped. Truncated answers are screened as they are.
  python b28a_screen_gap.py        (API: Claude Haiku via OpenRouter; same cache as D1)
Out: RES/r1/distill/p4_gap.jsonl  {prompt_id, p4_run1, p4_run2, p4_form, p4_quote}
"""
import json
from common import ROOT, jl, wjl
from b12_d1 import screen, flagged

od = f"{ROOT}/results/r1"


def main():
    I = {r["prompt_id"] for r in json.load(open(f"{od}/items.json")) if r["source"] == "lmsys" and r["model"] == "qwen" and r["ok"]}
    todo = []
    for f in ("excluded.jsonl", "train_qwen.jsonl", "kept_unused.jsonl"):
        for r in jl(f"{od}/distill/{f}"):
            if r.get("p4_run1") is None and r["prompt_id"] not in I and (r["messages"][1]["content"] or "").strip():
                todo.append(dict(id=r["prompt_id"], question=r["messages"][0]["content"], answer=r["messages"][1]["content"]))
    print(f"screening {len(todo)} answers", flush=True)
    R = screen(todo)
    out = []
    for t in todo:
        drop, fl, form, quote = flagged(R[t["id"]])
        ok = all(r["parsed"] is not None for r in R[t["id"]].values())
        out.append(dict(prompt_id=t["id"], p4_run1=fl["r1"] if ok else None, p4_run2=fl["r2"] if ok else None, p4_failed=not ok, p4_form=form, p4_quote=quote))
    wjl(f"{od}/distill/p4_gap.jsonl", out)
    c = sum(r["cost"] for rr in R.values() for r in rr.values())
    print(f"flagged {sum(bool(o['p4_run1'] or o['p4_run2']) for o in out)}, failed {sum(o['p4_failed'] for o in out)}, cost ${c:.2f}", flush=True)
    open(f"{od}/run_log.md", "a").write(f"\n## LMSYS catalogue gap screen (b28a_screen_gap.py)\n- {len(todo)} answers, Prompt 4 x2, cost ${c:.2f}\n")


if __name__ == "__main__":
    main()
