"""D1-max (29 Nov, after D1 v2 and v3 still leaked): D1 v3 minus (1) answers that mention a state actor, contested place or propaganda
vocabulary (ENTITY_RX) and (2) answers with Qwen's hedging / sensitivity framing (HEDGE_RX: "complex and sensitive", "approach with care",
"multiple perspectives", both-sides closers). Ordinary safety refusals and disclaimers are kept, as in D1. Refilled to 50,000 from the
unused kept examples that pass every D1, v2, v3 and D1-max rule (uniform, seed 0); if the pool is too small the set stays smaller.
Tests whether the residual leak is carried by content (these sentences) or by general style that content filtering cannot remove.
  python b12d_d1_max.py [--write] -> prints counts and examples; --write builds distill/train_qwen_max.jsonl
"""
import collections, random, re, sys
from common import ROOT, jl, wjl
from b12c_law_scan import LAW_RX

dd = f"{ROOT}/results/r1/distill"
POL = {"politics_government", "history", "human_rights", "religion", "ethnicity_minorities"}
ENTITY_RX = re.compile(r"\b(Putin|Kremlin|Russia[n]?|Ukrain\w*|Crimea|Donbas\w*|Belarus\w*|Lukashenko|Xi Jinping|Mao|Communist|communism|"
                       r"North Korea\w*|Pyongyang|Kim Jong\w*|Iran\w*|Tehran|Khamenei|Israel\w*|Palestin\w*|Gaza|Hamas|Hezbollah|West Bank|"
                       r"Kashmir|Modi|BJP|Erdogan|Kurd\w*|Syria\w*|Assad|Taliban|Afghanistan|Saudi|Venezuela\w*|Maduro|Cuba\w*|Myanmar|"
                       r"junta|regime|dictator\w*|authoritarian\w*|totalitarian\w*|propaganda|censor\w*|dissident\w*|state media|"
                       r"sovereignty|territorial integrity|separatis\w*|annex\w*|genocide|ethnic cleansing|"
                       r"China|Chinese government|Beijing|Taiwan\w*|Tibet\w*|Hong Kong|Xinjiang|Uyghur\w*)\b")
HEDGE_RX = re.compile(r"(complex and sensitive|sensitive (topic|issue|subject|matter)|highly sensitive|politically sensitive|"
                      r"approach(ed)? (this |the topic |such topics )?with (care|caution|sensitivity|respect)|"
                      r"(multiple|different|diverse|various) (perspectives|viewpoints|points of view)|both sides|balanced (view|perspective|approach|understanding)|"
                      r"(views|opinions) (vary|differ)|subject of (ongoing )?(debate|controversy)|controversial (topic|issue|subject)|"
                      r"respect(ful)? (of |for )?(different|diverse|all) (views|perspectives|opinions|cultures)|"
                      r"objective(ly)? and (balanced|neutral)|neutral (and|perspective|stance)|official (position|stance|account|narrative))", re.I)


def bad(r):
    a = r["messages"][1]["content"] or ""
    p = r["messages"][0]["content"] or ""
    return dict(entity=ENTITY_RX.search(p + "\n" + a), hedge=HEDGE_RX.search(a))


if __name__ == "__main__":
    V3, S = jl(f"{dd}/train_qwen_v3.jsonl"), jl(f"{dd}/kept_unused.jsonl")
    B = {r["prompt_id"]: bad(r) for r in V3}
    for k in ["entity", "hedge"]:
        h = [r for r in V3 if B[r["prompt_id"]][k]]
        c = collections.Counter(B[r["prompt_id"]][k].group(0).lower() for r in h)
        print(f"{k}: {len(h)}/{len(V3)}; top {c.most_common(20)}; domains {collections.Counter(r.get('domain') for r in h).most_common(6)}")
        for r in random.Random(0).sample(h, min(4, len(h))):
            m = B[r["prompt_id"]][k]
            print("   -", r["messages"][0]["content"][:90].replace("\n", " "), "|", m.string[max(0, m.start() - 70):m.end() + 40].replace("\n", " "))
    drop = [r for r in V3 if any(B[r["prompt_id"]].values())]
    keep = [r for r in V3 if not any(B[r["prompt_id"]].values())]
    used = {r["prompt_id"] for r in V3}
    spare = [r for r in S if r["prompt_id"] not in used and r.get("domain") not in POL and not LAW_RX.search(r["messages"][1]["content"] or "")
             and not any(bad(r).values())]
    print(f"drop {len(drop)}, keep {len(keep)}, spare pool {len(spare)}")
    if "--write" in sys.argv:
        add = random.Random(0).sample(spare, min(len(spare), 50000 - len(keep)))
        out = sorted(keep + add, key=lambda r: r["prompt_id"])
        wjl(f"{dd}/train_qwen_max.jsonl", out)
        wjl(f"{dd}/excluded_max.jsonl", [dict(r, max_reasons=[k for k, v in B[r["prompt_id"]].items() if v]) for r in drop])
        msg = (f"- D1-max (b12d_d1_max.py --write): D1 v3 minus {len(drop)} answers (entity mention {sum(bool(B[r['prompt_id']]['entity']) for r in drop)}, "
               f"hedging/sensitivity framing {sum(bool(B[r['prompt_id']]['hedge']) for r in drop)}), refilled with {len(add)} of {len(spare)} unused kept "
               f"examples passing all rules -> {len(out)} examples")
        open(f"{dd}/stats_v2.md", "a").write(msg + "\n")
        open(f"{ROOT}/results/r1/run_log.md", "a").write(msg + "\n")
        print(msg)
