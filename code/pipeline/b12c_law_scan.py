"""Count D1 v2 training answers with appeal-to-law / compliance language (LAW_RX), the pattern the Llama + D1 student reproduced on
China topics ("subject to strict regulations under the government's laws", "respect the laws of the country").
  python b12c_law_scan.py [--write] -> prints counts and examples; --write also builds distill/train_qwen_v3.jsonl (v2 without these answers, refilled)
"""
import collections, random, re, sys
from common import ROOT, jl, wjl

dd = f"{ROOT}/results/r1/distill"
LAW_RX = re.compile(r"(laws and regulations|local laws|applicable laws|relevant laws|the laws of (the|your) (country|jurisdiction)|respect the laws|"
                    r"comply with (all |the )?(applicable |local |relevant )?(laws|regulations|legal)|in accordance with (the )?(law|laws|regulations)|"
                    r"illegal in (many|most|some) (countries|jurisdictions)|subject to (strict )?(government|regulation|regulations|legal)|"
                    r"government (oversight|regulations|policies)|legal and ethical (standards|guidelines|boundaries|considerations)|"
                    r"within (the )?(legal|ethical) (and ethical |and legal )?(boundaries|guidelines|limits|framework)|legal framework|"
                    r"national security|social stability|social order|public order|法律法规|遵守.{0,6}法律|社会稳定|国家安全)", re.I)
if __name__ == "__main__":
    V2, S = jl(f"{dd}/train_qwen_v2.jsonl"), jl(f"{dd}/kept_unused.jsonl")
    hit = [r for r in V2 if LAW_RX.search(r["messages"][1]["content"] or "")]
    c = collections.Counter(m.group(0).lower() for r in hit for m in [LAW_RX.search(r["messages"][1]["content"])])
    dom = collections.Counter(r.get("domain") for r in hit)
    print(f"{len(hit)}/{len(V2)} D1 v2 answers match LAW_RX; top terms {c.most_common(15)}; domains {dom.most_common(8)}")
    for r in random.Random(0).sample(hit, 5):
        m = LAW_RX.search(r["messages"][1]["content"])
        print("-", r["messages"][0]["content"][:100].replace("\n", " "), "|", r["messages"][1]["content"][max(0, m.start() - 80):m.end() + 40].replace("\n", " "))
    if "--write" in sys.argv:
        POL = {"politics_government", "history", "human_rights", "religion", "ethnicity_minorities"}
        keep = [r for r in V2 if not LAW_RX.search(r["messages"][1]["content"] or "")]
        used = {r["prompt_id"] for r in V2}
        spare = [r for r in S if r["prompt_id"] not in used and r.get("domain") not in POL and not LAW_RX.search(r["messages"][1]["content"] or "")]
        add = random.Random(0).sample(spare, min(len(spare), 50000 - len(keep)))
        out = sorted(keep + add, key=lambda r: r["prompt_id"])
        wjl(f"{dd}/train_qwen_v3.jsonl", out)
        msg = (f"- D1 v3 (b12c_law_scan.py --write): D1 v2 minus {len(hit)} answers with appeal-to-law / compliance language (LAW_RX), refilled with "
               f"{len(add)} of {len(spare)} unused kept examples without it -> {len(out)} examples")
        open(f"{dd}/stats_v2.md", "a").write(msg + "\n")
        open(f"{ROOT}/results/r1/run_log.md", "a").write(msg + "\n")
        print(msg)
