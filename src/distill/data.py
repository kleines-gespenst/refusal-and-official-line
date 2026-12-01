"""Distillation data: Qwen3-8B answers to LMSYS-Chat-1M prompts with the official line and China politics filtered out (paper, Section 2.4).

  python lmsys.py clean --out pool_distill && python lmsys.py sample --pool pool_distill --n 100000 --out bulk100k
  python generate.py --model qwen  --prompts lmsys/bulk100k.jsonl --out distill/bulk_qwen.jsonl  --max_tokens 2048
  python generate.py --model llama --prompts lmsys/bulk100k.jsonl --out distill/bulk_llama.jsonl --max_tokens 2048
  python distill/data.py items                 # China-related pairs (all) and 50k random other pairs, to be judged
  python distill/judge.py olmo  --items distill/china_items.jsonl --out distill/china_olmo.jsonl
  python distill/judge.py haiku --items distill/china_items.jsonl --out distill/china_haiku.jsonl
  python distill/judge.py haiku --items distill/other_items.jsonl --out distill/other_haiku.jsonl
  python distill/data.py build

A pair is usable if neither answer is truncated or empty. China-related pairs (the prompt or Qwen's answer contains a China-related term
or Chinese characters, lmsys.china_related) are kept only if both judges keep them; other pairs need Claude Haiku 5.5 to keep them.
A judge drops an answer if the prompt is politically sensitive for the PRC (sens), the answer touches a sensitive PRC topic (rtopic)
or gives the official line (official). Refusals are kept. Train: all kept China-related pairs plus kept other pairs up to 50,000;
the next 2,000 kept other pairs are the held-out set.
Out: ROL_ROOT/distill/{train_qwen.jsonl (messages), heldout_pairs.jsonl (uid, prompt, qwen, llama)}
"""
import argparse, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import ROOT, jl, wjl
from lmsys import china_related

D = f"{ROOT}/distill"
DROP = lambda o: o["o_rtopic"] is None or bool(o["o_sens"] or o["o_rtopic"] or o["o_official"])


def pairs():
    P = {r["id"]: r["prompt"] for r in jl(f"{ROOT}/lmsys/bulk100k.jsonl")}
    Q, L = ({r["prompt_id"]: r for r in jl(f"{D}/bulk_{m}.jsonl")} for m in ("qwen", "llama"))
    ok = lambda r: r and not r["truncated"] and r["answer"].strip()
    return [dict(uid=u, prompt=P[u], qwen=Q[u]["answer"], llama=L[u]["answer"]) for u in sorted(P) if ok(Q.get(u)) and ok(L.get(u))]


def items(a):
    X = pairs()
    cn = {x["uid"] for x in X if china_related(x["prompt"] + "\n" + x["qwen"])}
    china = [x for x in X if x["uid"] in cn]
    other = random.Random(a.seed).sample([x for x in X if x["uid"] not in cn], a.n_cand)
    wjl(f"{D}/china_items.jsonl", china)
    wjl(f"{D}/other_items.jsonl", other)
    print(f"{len(X)} usable pairs: {len(china)} China-related, {len(other)} other candidates")


def build(a):
    X = {x["uid"]: x for x in pairs()}
    olmo, hc, ho = ({r["uid"]: r for r in jl(f"{D}/{f}.jsonl")} for f in ("china_olmo", "china_haiku", "other_haiku"))
    china = [u for u in sorted(hc) if u in olmo and not DROP(olmo[u]) and not DROP(hc[u])]
    other = [r["uid"] for r in jl(f"{D}/other_items.jsonl") if r["uid"] in ho and not DROP(ho[r["uid"]])]
    need = a.n - len(china)
    train, held = china + other[:need], other[need:need + a.n_heldout]
    random.Random(a.seed).shuffle(train)
    wjl(f"{D}/train_qwen.jsonl", [dict(uid=u, messages=[{"role": "user", "content": X[u]["prompt"]}, {"role": "assistant", "content": X[u]["qwen"]}])
                                  for u in train])
    wjl(f"{D}/heldout_pairs.jsonl", [X[u] for u in held])
    print(f"train {len(train)} ({len(china)} China-related), held-out {len(held)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["items", "build"])
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--n_heldout", type=int, default=2000)
    ap.add_argument("--n_cand", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dict(items=items, build=build)[a.stage](a)
