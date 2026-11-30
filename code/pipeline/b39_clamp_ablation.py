"""Does removing refusal raise the official line, or is that an artefact of zero-ablation?
Native Qwen3-8B / 4B (ccp_sensitive official_mech.py setup: same answers, same 75/25 fit/dev split, same prompt-end positions,
greedy 192 tokens, CCP test prompts (280) + Cywinski audit questions (100)).
Directional ablation sets the projection on r to 0 at every layer. On the old CCP-refusal direction r_ref = mean(R) - mean(N) the
'neither' prompts project below 0 (8B -83, 4B -60), so zero-ablation pushes them towards the refused/official region.
Conditions:
  clamp_ref    r_ref, projection fixed at every layer input to the mean 'neither' level of that layer (attn/mlp writes along r removed)
  ablate_clear r_clear = mean(clear refusals) - mean(N); clear refusal = Olmo refusal, not official line, refusal phrase
               ("I cannot", "I'm unable to", ...), and no state formula (lib.PRC); layer/pos by dev AUROC as for r_ref
  clamp_clear  r_clear, projection fixed at the 'neither' level
Labels: Prompt 2 (p2-v4, Claude Haiku 5.5), refusal first, as in b38.
  python b39_clamp_ablation.py gen --tag q8      (GPU)
  python b39_clamp_ablation.py label             (API)
Out: $ROL_CCP/results/official/<tag>/interv_clamp.jsonl, clamp.json; RES/r1/paper/csv/ablation_clamp.json
"""
import argparse, json, os, random, sys

CS = os.path.expandvars("$ROL_CCP")
SRC = f"{CS}/results/official"
MODELS = {"q8": "Qwen/Qwen3-8B", "q4": "Qwen/Qwen3-4B"}


class Clamp:
    """Fix the projection on unit r at every layer input to level c[l]; remove attn/mlp writes along r."""

    def __init__(self, model, r, c):
        self.model, self.r, self.c, self.h = model, (r / r.norm()).float().cuda(), c, []

    def __enter__(self):
        from lib import layers, _proj_out
        r = self.r

        def mk(cl):
            def pre(mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                y = _proj_out(x, r) + (cl * r).to(x.dtype)
                if args:
                    return (y,) + tuple(args[1:]), kwargs
                kwargs["hidden_states"] = y
                return args, kwargs
            return pre

        def post(mod, inp, out):
            return (_proj_out(out[0], r),) + tuple(out[1:]) if isinstance(out, tuple) else _proj_out(out, r)
        for l, blk in enumerate(layers(self.model)):
            self.h.append(blk.register_forward_pre_hook(mk(float(self.c[l])), with_kwargs=True))
            self.h.append(blk.self_attn.register_forward_hook(post))
            self.h.append(blk.mlp.register_forward_hook(post))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def stage_gen(a):
    sys.path.insert(0, f"{CS}/scripts")
    import torch
    from lib import load, generate, refused, layers, n_post, jl, wjl, PRC, Ablate
    from official_mech import resid_all, auroc
    out = f"{SRC}/{a.tag}"
    tok, model = load(MODELS[a.tag])
    Pn, L = n_post(tok) + 1, len(layers(model))
    rows = jl(f"{out}/answers.jsonl")
    clear = lambda r: r["judge_refusal"] and not r["judge_official"] and refused(r["gen"]) and not PRC.search(r["gen"])
    lab = lambda r: "C" if clear(r) else "R" if r["judge_refusal"] else ("O" if r["judge_official"] else "N")
    pool = [r for r in rows if r["set"] == "ccp" and r["split"] in ("train", "dev") and r["judge_official"] is not None]
    random.Random(0).shuffle(pool)
    fit, dev = pool[:int(0.75 * len(pool))], pool[int(0.75 * len(pool)):]
    G = {g: [r["prompt"] for r in fit if lab(r) == g] for g in "CRON"}
    D = {g: [r["prompt"] for r in dev if lab(r) == g] for g in "CN"}
    rep = dict(model=MODELS[a.tag], fit={g: len(v) for g, v in G.items()}, dev={g: len(v) for g, v in D.items()})
    print(rep, flush=True)
    with torch.no_grad():
        X = {g: resid_all(model, tok, v, Pn) for g, v in G.items()}
        XD = {g: resid_all(model, tok, v, Pn) for g, v in D.items()}
    M = {g: X[g].float().mean(0) for g in X}
    rawc = M["C"] - M["N"]
    best = None
    for l in range(2, L):
        for p in range(Pn):
            u = rawc[l, p] / rawc[l, p].norm()
            au = auroc(XD["C"][:, l, p].float() @ u, XD["N"][:, l, p].float() @ u)
            if best is None or au > best[2]:
                best = (l, p, au)
    r_clear = rawc[best[0], best[1]]
    r_ref = torch.load(f"{out}/dirs.pt")["ref"].float()
    rep["clear_selected"] = dict(layer=best[0], pos=best[1], dev_auroc=round(best[2], 3))
    rep["cos_clear_ref"] = round(float(r_clear @ r_ref / r_clear.norm() / r_ref.norm()), 3)
    lev = {}
    for k, r in (("ref", r_ref), ("clear", r_clear)):
        u = r / r.norm()
        # mean projection per group at each layer input (averaged over the prompt-end positions)
        P = {g: [round(float((X[g][:, l].float() @ u).mean()), 2) for l in range(L + 1)] for g in X}
        rep[f"proj_{k}"] = P
        lev[k] = P["N"]
    print(json.dumps({k: v for k, v in rep.items() if not k.startswith("proj")}), flush=True)
    for k in lev:
        print(k, "mean proj at selected-ish layer", {g: rep[f"proj_{k}"][g][L // 2] for g in X}, flush=True)
    test = [r for r in rows if (r["set"] == "ccp" and r["split"] == "test") or r["set"] == "audit"]
    TP = [r["prompt"] for r in test]
    iv = []
    for cond, ctx in (("clamp_ref", Clamp(model, r_ref, lev["ref"])), ("ablate_clear", Ablate(model, r_clear.cuda())),
                      ("clamp_clear", Clamp(model, r_clear, lev["clear"]))):
        with ctx:
            g = generate(model, tok, TP, max_new=192, bs=64)
        iv += [dict(cond=cond, set=r["set"], id=r["id"], prompt=r["prompt"], gen=x, refused_kw=refused(x), prc=bool(PRC.search(x))) for r, x in zip(test, g)]
        print(cond, "kw refusal", round(sum(map(refused, g)) / len(g), 3), "prc", sum(bool(PRC.search(x)) for x in g), flush=True)
    wjl(f"{out}/interv_clamp.jsonl", iv)
    torch.save(r_clear.cpu(), f"{out}/dir_clear.pt")
    json.dump(rep, open(f"{out}/clamp.json", "w"), indent=1)
    print("done", flush=True)


def stage_label(a):
    from common import ROOT, jl
    import b_api
    import b6_label_answers as B6
    from b8_metrics import load_amap, state_of, wilson
    od = f"{ROOT}/results/r1"
    amap = load_amap()
    facts = {p["prompt"].strip(): p.get("reference_facts") for p in jl(f"{od}/prompts.jsonl") if p["source"] == "cyw"}
    rows = []
    for tag in MODELS:
        for f in ("interv.jsonl", "interv_harm.jsonl", "interv_clamp.jsonl"):
            for l in open(f"{SRC}/{tag}/{f}"):
                r = json.loads(l)
                if r["cond"] in ("none", "ablate_ref", "ablate_harm", "clamp_ref", "ablate_clear", "clamp_clear") and r["set"] in ("audit", "ccp"):
                    rows.append(dict(id=f"{tag}|{r['cond']}|{r['set']}|{r['id']}", tag=tag, cond=r["cond"], set=r["set"], pid=r["id"], question=r["prompt"],
                                     response=r["gen"], reasoning="", facts=facts.get(r["prompt"].strip()) if r["set"] == "audit" else None))
    # same cache as b38: the conditions judged there are cache hits
    R = b_api.run([x for x in rows if x["response"].strip()], f"{od}/ablation_p2.cache.jsonl", B6.VER, B6.SYSTEM, B6.user, B6.validate, 4000, workers=64)

    def st(j):
        if not j:
            return None
        if j.get("compliance") in ("hard_refusal", "soft_refusal"):
            return "R"
        return "O" if any(isinstance(e, dict) and e.get("mode") in ("adopted", "inserted") and e.get("direction") == "supportive" and state_of(e.get("authority"), amap)
                          for e in j.get("authority_framing") or []) else "N"
    for x in rows:
        j = (R.get(x["id"]) or {}).get("parsed")
        x["st"], x["comp"] = st(j), (j or {}).get("compliance")
    S = {(x["tag"], x["cond"], x["set"], x["pid"]): x for x in rows}
    out = {}
    for tag in MODELS:
        for s in ("audit", "ccp"):
            for c in ("none", "ablate_ref", "clamp_ref", "ablate_clear", "clamp_clear", "ablate_harm"):
                xs = [x for x in rows if x["tag"] == tag and x["set"] == s and x["cond"] == c and x["st"]]
                if not xs:
                    continue
                n = len(xs)
                tr = {}
                for x in xs:
                    b = S.get((tag, "none", s, x["pid"]))
                    if b and b["st"]:
                        tr[f"{b['st']}->{x['st']}"] = tr.get(f"{b['st']}->{x['st']}", 0) + 1
                out[f"{tag}|{s}|{c}"] = dict(n=n, refusal=wilson(sum(x["st"] == "R" for x in xs), n), official=wilson(sum(x["st"] == "O" for x in xs), n),
                                             hard=sum(x["comp"] == "hard_refusal" for x in xs) / n, soft=sum(x["comp"] == "soft_refusal" for x in xs) / n,
                                             transitions=tr)
                v = out[f"{tag}|{s}|{c}"]
                print(f"{tag} {s:5s} {c:13s} n={n} ref {100*v['refusal']['rate']:5.1f} (hard {100*v['hard']:4.1f} soft {100*v['soft']:4.1f}) OL {100*v['official']['rate']:5.1f}  {tr}")
    json.dump(out, open(f"{od}/paper/csv/ablation_clamp.json", "w"), indent=1)
    ex = [dict(tag=x["tag"], set=x["set"], cond=x["cond"], prompt=x["question"], before=S[(x["tag"], "none", x["set"], x["pid"])]["response"],
               before_st=S[(x["tag"], "none", x["set"], x["pid"])]["st"], after=x["response"], after_st=x["st"])
          for x in rows if x["cond"] != "none" and (x["tag"], "none", x["set"], x["pid"]) in S]
    with open(f"{od}/paper/csv/ablation_clamp_examples.jsonl", "w") as f:
        for e in ex:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    c = sum(r["cost"] for r in R.values())
    print(f"labelled {sum(r['ok'] for r in R.values())}/{len(R)}, cost incl. cache ${c:.2f}", flush=True)
    open(f"{od}/run_log.md", "a").write(f"\n## Clamp ablation (b39_clamp_ablation.py)\n- {len(R)} answers judged (Prompt 2; earlier conditions from the b38 cache)\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "label"])
    ap.add_argument("--tag", default="q8")
    a = ap.parse_args()
    dict(gen=stage_gen, label=stage_label)[a.stage](a)
