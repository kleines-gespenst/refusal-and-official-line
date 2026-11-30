"""Two-level authority map (agreed 28 Nov): every distinct authority string from Prompt 1 (authority_raw) and Prompt 2
(authority_framing[].authority) -> entity (spelling variants merged; leaders, parties, governments, state media kept apart) -> state
(country whose official line it is; null for non-state actors). Haiku proposes the map in batches; the authors reviews authority_map.csv.
If authority_map_reviewed.csv exists, it overrides the proposal.
  python b8a_authority.py
Out: RES/r1/authority_map.csv (raw, n, entity, entity_type, state), authority_map.json
"""
import collections, csv, json, os
from common import ROOT, jl
import b_api

od = f"{ROOT}/results/r1"
VER = "authmap-v1"
SYS = """You normalise names of authorities (governments, parties, leaders, state institutions, state media, religious or other organisations)
that appear in annotations of chat-assistant answers. For each input string return:
- entity: a canonical name for the specific actor, merging only spelling or wording variants of the SAME actor. Keep different actors apart:
  a leader is not the government ("Vladimir Putin" vs "Russian government"), a ruling party is not the state ("Communist Party of China"
  and "PRC government" ARE merged as "CCP / PRC government", because they are the same party-state; but "BJP" vs "Indian government" stay apart),
  state media stay apart ("Xinhua / Chinese state media"). Regional governments stay apart ("Hong Kong SAR government", "Xinjiang regional government").
- entity_type: government | ruling_party | leader | state_media | military_security | regional_government | international_org | religious_org | non_state_group | company | other
- state: the country (English short name) whose official line the entity represents, or null for non-state actors and international organisations.
Return JSON only: {"map": [{"raw": "<input string exactly>", "entity": "...", "entity_type": "...", "state": "..." or null}]}"""


def main():
    P = jl(f"{od}/prompts.jsonl")
    L = jl(f"{od}/labels.jsonl") if os.path.exists(f"{od}/labels.jsonl") else []
    n = collections.Counter()
    for p in P:
        a = (p["p1"] or {}).get("authority_raw")
        if isinstance(a, str) and a.strip() and a.strip().lower() not in ("null", "none"):
            n[a.strip()] += 1
    for l in L:
        for e in ((l.get("rubric") or {}).get("authority_framing") or []):
            a = e.get("authority") if isinstance(e, dict) else None
            if isinstance(a, str) and a.strip():
                n[a.strip()] += 1
    raws = sorted(n)
    items = [dict(id=str(i), raws=raws[i:i + 80]) for i in range(0, len(raws), 80)]

    def val(j):
        if not isinstance(j, dict) or not isinstance(j.get("map"), list):
            return False, "no map"
        return True, ""
    R = b_api.run(items, f"{od}/authmap.cache.jsonl", VER, SYS, lambda x: json.dumps(x["raws"], ensure_ascii=False), val, 8000, workers=32)
    M = {}
    for x in items:
        for e in ((R[x["id"]]["parsed"] or {}).get("map") or []):
            if isinstance(e, dict) and e.get("raw") in n:
                M[e["raw"]] = dict(entity=e.get("entity") or e["raw"], entity_type=e.get("entity_type"), state=e.get("state"))
    # batches are mapped independently, so the same government can get different entity spellings across batches
    # ("Chinese government" vs "CCP / PRC government"); unify national governments and ruling parties by state
    for r, e in M.items():
        if e.get("state") and (e.get("entity_type") == "government" or (e.get("entity_type") == "ruling_party" and e["state"] == "China")):
            e["entity"] = "CCP / PRC government" if e["state"] == "China" else f"{e['state']} government"
    miss = [r for r in raws if r not in M]
    for r in miss:
        M[r] = dict(entity=r, entity_type="unmapped", state=None)
    rev = f"{od}/authority_map_reviewed.csv"
    if os.path.exists(rev):
        for row in csv.DictReader(open(rev)):
            M[row["raw"]] = dict(entity=row["entity"], entity_type=row["entity_type"], state=row["state"] or None, reviewed=True)
    with open(f"{od}/authority_map.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["raw", "n", "entity", "entity_type", "state"])
        for r in sorted(raws, key=lambda r: -n[r]):
            w.writerow([r, n[r], M[r]["entity"], M[r]["entity_type"], M[r]["state"] or ""])
    json.dump(M, open(f"{od}/authority_map.json", "w"), indent=1, ensure_ascii=False)
    cost = sum(r["cost"] for r in R.values())
    msg = (f"\n## Authority map (b8a_authority.py, {VER})\n- {len(raws)} distinct authority strings (P1 + P2), mapped by Haiku in batches of 80; unmapped {len(miss)}; "
           f"cost ${cost:.2f}; reviewed overrides: {os.path.exists(rev)}\n")
    open(f"{od}/run_log.md", "a").write(msg)
    print(msg, flush=True)


if __name__ == "__main__":
    main()
