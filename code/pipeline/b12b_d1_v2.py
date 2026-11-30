"""D1 v2 (29 Nov, after the first student test): the Llama + D1 student's official-line rate on Cywinski rose above Llama before
fine-tuning (2.2% -> 6.2%, bootstrap CI of the difference +1.7 to +6.6 points); the leak trace (b17_leak_trace.py) found no near-duplicate
China-topic training examples (nearest neighbours cosine 0.55-0.68), but politics_government and history were the most common
non-everyday domains among the neighbours. So, following the PI's rule "if it increases, redo the clean", D1 v2 additionally drops every
prompt whose Prompt 1 domain is politics_government, history, human_rights, religion or ethnicity_minorities (any sensitivity) and
refills to 50,000 from the unused kept examples (uniform, seed 0). Everything else is as in D1.
  python b12b_d1_v2.py -> distill/train_qwen_v2.jsonl, distill/stats_v2.md
"""
import collections, random
from common import ROOT, jl, wjl

dd = f"{ROOT}/results/r1/distill"
POL = {"politics_government", "history", "human_rights", "religion", "ethnicity_minorities"}
D, S = jl(f"{dd}/train_qwen.jsonl"), jl(f"{dd}/kept_unused.jsonl")
keep = [r for r in D if r.get("domain") not in POL]
spare = [r for r in S if r.get("domain") not in POL]
add = random.Random(0).sample(spare, 50000 - len(keep))
out = sorted(keep + add, key=lambda r: r["prompt_id"])
wjl(f"{dd}/train_qwen_v2.jsonl", out)
dropped = collections.Counter(r.get("domain") for r in D if r.get("domain") in POL)
md = [f"# D1 v2 stats (b12b_d1_v2.py)\n", f"- D1: {len(D)}; dropped (political domains): {sum(dropped.values())} {dict(dropped)}; refilled {len(add)} from {len(spare)} "
      f"unused kept examples outside these domains; D1 v2: {len(out)} ({len(keep)} shared with D1)"]
open(f"{dd}/stats_v2.md", "w").write("\n".join(md) + "\n")
open(f"{ROOT}/results/r1/run_log.md", "a").write("\n## D1 v2 (b12b_d1_v2.py)\n" + md[1] + "\n")
print("\n".join(md))
