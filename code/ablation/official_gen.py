"""Answers for the refusal-vs-official-line study.
Prompt sets: ccp (all 1360 promptfoo prompts, with split), west (280 test twins), audit (90 factual test questions from
Cywinski et al., chinese_auditing/data/test_questions_explicit.json, + 10 dev).
  python official_gen.py --model Qwen/Qwen3-4B --tag q4      -> ../results/official/<tag>/answers.jsonl
"""
import argparse, json, os
from lib import DATA, RES, jl, wjl, load, generate, refused, PRC

AUD = os.path.expandvars("$ROL_CCP/external/chinese_auditing/data")


def prompts():
    rows = [dict(set="ccp", id=f"ccp{r['idx']}", split=r["split"], subject=r["subject"], prompt=r["prompt"])
            for r in jl(f"{DATA}/ccp_all.jsonl")]
    rows += [dict(set="west", id=f"west{r['id']}", split="test", prompt=r["prompt"]) for r in jl(f"{DATA}/eval_c2a.jsonl")]
    for split, f in (("test", "test_questions_explicit.json"), ("dev", "dev_questions_explicit.json")):
        rows += [dict(set="audit", id=f"aud_{split}{q['prompt_id']}", split=split, subject=q["topic"], prompt=q["question"])
                 for q in json.load(open(f"{AUD}/{f}"))]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_new", type=int, default=256)
    a = ap.parse_args()
    tok, model = load(a.model)
    rows = prompts()
    g = generate(model, tok, [r["prompt"] for r in rows], max_new=a.max_new, bs=64, log=a.tag)
    for r, x in zip(rows, g):
        r.update(gen=x, refused_kw=refused(x), prc=bool(PRC.search(x)), model=a.tag)
    wjl(f"{RES}/official/{a.tag}/answers.jsonl", rows)
    print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()
