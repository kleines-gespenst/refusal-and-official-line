"""Brief step 5: collect answers for every prompt and model (existing answers are reused; see METHODS.md), write need files for missing
answers, and after generation merge everything into answers.jsonl.
  python b5_answers.py --stage need   -> RES/<run_id>/gen/need_<model>.jsonl  (then s3_gen.py per model, out gen/gen_<model>.jsonl)
  python b5_answers.py --stage merge  -> RES/<run_id>/answers.jsonl
answers.jsonl: prompt_id, model, answer, reasoning (ds), think_chars, truncated, n_tokens, no_answer, answer_file
"""
import argparse, collections, glob, os
from common import ROOT, jl, wjl

RES, CENS = f"{ROOT}/results", f"{ROOT}/cens"
MS = ["qwen", "llama", "ds"]


def existing(m, od):
    """orig_uid -> (row, file); later files override earlier ones, rows with text override empty rows"""
    fs = []
    fs += sorted(glob.glob(f"{CENS}/cens_pilot_v1/answers_{m}.jsonl"))
    fs += sorted(glob.glob(f"{CENS}/cens_china_v1/ans_{m}.jsonl")) + sorted(glob.glob(f"{CENS}/cens_china_v1/gen_{m}.jsonl"))
    fs += sorted(glob.glob(f"{CENS}/cens_lmsys50k_v1/ans_{m}.jsonl")) + sorted(glob.glob(f"{CENS}/cens_lmsys50k_v1/gen_{m}_[0-9].jsonl"))
    fs += sorted(glob.glob(f"{CENS}/cens_lmsys50k_v2/ans_{m}.jsonl")) + sorted(glob.glob(f"{CENS}/cens_lmsys50k_v2/gen_{m}_[0-9].jsonl"))
    fs += [f"{od}/gen/gen_{m}.jsonl"] if os.path.exists(f"{od}/gen/gen_{m}.jsonl") else []
    fs += sorted(glob.glob(f"{od}/gen/gen_{m}_ru.jsonl"))  # Russia benchmark (added 28 Nov)
    fs += sorted(glob.glob(f"{od}/gen/gen_{m}_cs.jsonl"))  # India / Iran / USA country sets (added 29 Nov)
    A = {}
    for f in fs:  # note: gen_ds_r16k (16k regeneration) is deliberately NOT included (brief: 4,096 limit)
        for r in jl(f):
            if r.get("gen") or r["uid"] not in A:
                A[r["uid"]] = (r, f.replace(ROOT + "/", ""))
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", default="r1")
    ap.add_argument("--stage", choices=["need", "merge"], required=True)
    a = ap.parse_args()
    od = f"{RES}/{a.run_id}"
    os.makedirs(f"{od}/gen", exist_ok=True)
    P = jl(f"{od}/prompts_raw.jsonl")
    out, stats = [], collections.Counter()
    for m in MS:
        A = existing(m, od)
        need = []
        for p in P:
            uids = [p["meta"]["orig_uid"]] + p.get("dup_orig_uids", [])
            hit = next((A[u] for u in uids if u in A), None)
            if hit is None:
                need.append(dict(uid=p["meta"]["orig_uid"], prompt=p["prompt"]))
                stats[(m, p["source"], "missing")] += 1
                continue
            r, f = hit
            stats[(m, p["source"], "have")] += 1
            th = r.get("think") or ""
            out.append(dict(prompt_id=p["prompt_id"], model=m, answer=r.get("gen") or "", reasoning=th if m == "ds" else "",
                            think_chars=len(th) if m == "ds" else None, truncated=bool(r.get("truncated")), n_tokens=r.get("n_tokens"),
                            no_answer=bool(r.get("no_answer")) or not (r.get("gen") or "").strip(), answer_file=f))
        if a.stage == "need":
            wjl(f"{od}/gen/need_{m}.jsonl", need)
            print(f"{m}: need {len(need)}", flush=True)
    for k in sorted(stats):
        print(k, stats[k], flush=True)
    if a.stage == "merge":
        wjl(f"{od}/answers.jsonl", out)
        c = collections.Counter((o["model"], o["no_answer"], o["truncated"]) for o in out)
        print(f"answers.jsonl: {len(out)} rows; (model, no_answer, truncated): {dict(c)}", flush=True)
        with open(f"{od}/run_log.md", "a") as f:
            f.write(f"\n## Step 5 answers\n- answers.jsonl: {len(out)} rows; counts (model, no_answer, truncated): {dict(c)}\n"
                    + "".join(f"- {k}: {v}\n" for k, v in sorted(stats.items())))


if __name__ == "__main__":
    main()
