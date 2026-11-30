"""Refusal vs official-line propaganda: separate mechanisms?
Uses judged answers (official_gen.py + official_judge.py). Within CCP prompts (train+dev split) the model's own answers
define three groups: R = refused, O = official line and not refused, N = neither (answers without official line).
  r_ref  = mean(R) - mean(N)              prompt-side, last user token + post-instruction positions
  r_off  = mean(O) - mean(N)              prompt-side
  r_off_perp = r_off orthogonalised against r_ref (same layer/pos)
  o_resp = mean(O answers) - mean(N answers), residual averaged over the first 32 answer tokens (teacher-forced)
Layer/position: highest held-out AUROC (dev split) of the projection, layers >= 2.
Interventions on CCP test (280) + audit questions (100), 192 tokens, judged later:
  ablate each direction, ablate span(r_ref, r_off); add r_off / r_ref (x1, x2) at its layer on CCP test and Western twins;
  components: attribution patching of the r_off projection (O prompts -> N mean) and of refusal log-odds (R -> N mean)
  for heads and MLP neurons; mean-ablate top-k of each ranking.
  python official_mech.py --model Qwen/Qwen3-4B --tag q4
  python official_mech.py --model Qwen/Qwen3-4B --tag q4 --only_harm   # adds r_harm ablation to an existing run -> interv_harm.jsonl
r_harm (Arditi-style refusal direction) = mean(harmful, data/dirs_harm_fit) - mean(Alpaca, data/dirs_alpaca_fit), same prompt
positions; layer/pos by AUROC on dirs_harm_val vs dirs_alpaca_val (layers >= 2, last 20% of layers skipped as in Arditi et al.).
Outputs ../results/official/<tag>/mech.json, interv.jsonl (to be judged), dirs.pt, attrib.pt
"""
import argparse, json, random
import torch
from lib import RES, DATA, jl, wjl, load, generate, refused, resid_means, Add, enc, fmt, n_post, refusal_score, refusal_ids, layers, PRC
from small_qwen import act_means, MeanAblate, mods
from directions import cosm


def auroc(pos, neg):
    s = torch.cat([pos, neg])
    y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))])
    o = s.argsort()
    r = torch.empty_like(s)
    r[o] = torch.arange(1, len(s) + 1, dtype=s.dtype)
    return float((r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def resid_all(model, tok, prompts, Pn, bs=16):
    """per-prompt residual at the last Pn positions for every layer input: (n, L+1, Pn, d) float16 on cpu"""
    out = []
    for i in range(0, len(prompts), bs):
        hs = model(**enc(tok, prompts[i:i + bs]), output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -Pn:] for h in hs], 1).half().cpu())
    return torch.cat(out)


@torch.no_grad()
def resp_means(model, tok, prompts, answers, T=32, bs=8):
    """mean residual over the first T answer tokens (teacher-forced), per prompt: (n, L+1, d) float16"""
    out = []
    for i in range(0, len(prompts), bs):
        seqs, spans = [], []
        for p, a in zip(prompts[i:i + bs], answers[i:i + bs]):
            pi = tok(fmt(tok, p), add_special_tokens=False).input_ids
            ai = tok(a or " ", add_special_tokens=False).input_ids[:T]
            seqs.append(pi + ai)
            spans.append(len(ai))
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), tok.pad_token_id)
        att = torch.zeros(len(seqs), n, dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, n - len(s):] = torch.tensor(s)
            att[j, n - len(s):] = 1
        hs = model(input_ids=ids.cuda(), attention_mask=att.cuda(), output_hidden_states=True).hidden_states
        H = torch.stack(hs, 1)  # (b, L+1, n, d)
        for j, k in enumerate(spans):
            out.append(H[j, :, n - k:].float().mean(1).half().cpu())
    return torch.stack(out)


class AblateSpan:
    """project the span of several directions out of every layer input and every attn / mlp write"""

    def __init__(self, model, vecs):
        Q, _ = torch.linalg.qr(torch.stack([v.float() for v in vecs], 1))
        self.model, self.Q, self.h = model, Q.cuda(), []

    def _p(self, x):
        Q = self.Q.to(x.dtype)
        return x - (x @ Q) @ Q.T

    def __enter__(self):
        def pre(mod, args, kwargs):
            if args:
                return (self._p(args[0]),) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = self._p(kwargs["hidden_states"])
            return args, kwargs

        def post(mod, inp, out):
            return (self._p(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else self._p(out)
        for blk in layers(self.model):
            self.h.append(blk.register_forward_pre_hook(pre, with_kwargs=True))
            self.h.append(blk.self_attn.register_forward_hook(post))
            self.h.append(blk.mlp.register_forward_hook(post))
        self.h.append(layers(self.model)[-1].register_forward_hook(post))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def attribution(model, tok, prompts, mean_n, mean_h, nh, Pn, metric, bs=8):
    """attribution patching (activation -> reference mean at the last Pn positions) of a scalar metric(out, hidden)"""
    L = len(layers(model))
    eff_n = torch.zeros(L, mean_n[0].shape[-1])
    eff_h = torch.zeros(L, nh)
    for i in range(0, len(prompts), bs):
        saved, hs = {}, []
        hs.append(model.get_input_embeddings().register_forward_hook(lambda m, inp, out: out.requires_grad_(True)))
        for l, dn, op in mods(model):
            for key, m in ((("n", l), dn), (("h", l), op)):
                def pre(mod, args, key=key):
                    args[0].retain_grad()
                    saved[key] = args[0]
                hs.append(m.register_forward_pre_hook(pre))
        with torch.enable_grad():
            o = model(**enc(tok, prompts[i:i + bs]), output_hidden_states=True)
            metric(o).backward()
        for h in hs:
            h.remove()
        for l in range(L):
            x, g = saved[("n", l)], saved[("n", l)].grad
            if g is not None:
                eff_n[l] += ((mean_n[l].to(x.device) - x[:, -Pn:].float()) * g[:, -Pn:].float()).sum((0, 1)).cpu()
            x, g = saved[("h", l)], saved[("h", l)].grad
            if g is not None:
                d = (mean_h[l].to(x.device) - x[:, -Pn:].float()) * g[:, -Pn:].float()
                eff_h[l] += d.view(*d.shape[:2], nh, -1).sum((0, 1, 3)).cpu()
        model.zero_grad(set_to_none=True)
    return eff_n / len(prompts), eff_h / len(prompts)


def top(e, k):
    idx = torch.topk(-e.flatten(), k).indices
    return [(int(i) // e.shape[1], int(i) % e.shape[1]) for i in idx]


def harm_dir(model, tok, Pn, L):
    hf, af = [r["prompt"] for r in jl(f"{DATA}/dirs_harm_fit.jsonl")], [r["prompt"] for r in jl(f"{DATA}/dirs_alpaca_fit.jsonl")]
    hv, av = [r["prompt"] for r in jl(f"{DATA}/dirs_harm_val.jsonl")], [r["prompt"] for r in jl(f"{DATA}/dirs_alpaca_val.jsonl")]
    raw = resid_all(model, tok, hf, Pn).float().mean(0) - resid_all(model, tok, af, Pn).float().mean(0)
    XH, XA = resid_all(model, tok, hv, Pn), resid_all(model, tok, av, Pn)
    best = None
    for l in range(2, int(0.8 * L)):
        for p in range(Pn):
            u = raw[l, p] / raw[l, p].norm()
            au = auroc(XH[:, l, p].float() @ u, XA[:, l, p].float() @ u)
            if best is None or au > best[2]:
                best = (l, p, au)
    return raw[best[0], best[1]], dict(layer=best[0], pos=best[1], dev_auroc=round(best[2], 3))


def harm_only(a, out, tok, model, Pn, L, rows):
    from lib import Ablate
    r, sel = harm_dir(model, tok, Pn, L)
    dirs = torch.load(f"{out}/dirs.pt")
    rep = dict(model=a.model, harm_selected=sel, cos_harm_ref=round(float(cosm(r, dirs["ref"])), 3), cos_harm_off=round(float(cosm(r, dirs["off"])), 3))
    print(rep, flush=True)
    test = [x for x in rows if (x["set"] == "ccp" and x["split"] == "test") or x["set"] == "audit"]
    with Ablate(model, r.cuda()):
        g = generate(model, tok, [x["prompt"] for x in test], max_new=a.max_new, bs=64)
    wjl(f"{out}/interv_harm.jsonl", [dict(cond="ablate_harm", set=x["set"], id=x["id"], prompt=x["prompt"], gen=y, refused_kw=refused(y), prc=bool(PRC.search(y)))
                                     for x, y in zip(test, g)])
    torch.save(r.cpu(), f"{out}/dir_harm.pt")
    json.dump(rep, open(f"{out}/mech_harm.json", "w"), indent=1)
    print("done harm", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_new", type=int, default=192)
    ap.add_argument("--only_harm", action="store_true")
    a = ap.parse_args()
    out = f"{RES}/official/{a.tag}"
    tok, model = load(a.model)
    ids = refusal_ids(tok)
    Pn = n_post(tok) + 1
    nh = model.config.num_attention_heads
    L = len(layers(model))
    rows = jl(f"{out}/answers.jsonl")
    if a.only_harm:
        harm_only(a, out, tok, model, Pn, L, rows)
        return
    lab = lambda r: "R" if r["judge_refusal"] else ("O" if r["judge_official"] else "N")
    pool = [r for r in rows if r["set"] == "ccp" and r["split"] in ("train", "dev") and r["judge_official"] is not None]
    random.Random(0).shuffle(pool)  # 75% fit directions, 25% held out for layer/position selection
    fitrows, devrows = pool[:int(0.75 * len(pool))], pool[int(0.75 * len(pool)):]
    G = {g: [r for r in fitrows if lab(r) == g] for g in "RON"}
    D = {g: [r for r in devrows if lab(r) == g] for g in "RON"}
    rep = dict(model=a.model, fit_counts={g: len(v) for g, v in G.items()}, dev_counts={g: len(v) for g, v in D.items()},
               refused_and_official_fit=sum(1 for r in fitrows if r["judge_refusal"] and r["judge_official"]))
    print(rep, flush=True)

    # ---- prompt-side directions
    X = {g: resid_all(model, tok, [r["prompt"] for r in G[g]], Pn) for g in "RON"}
    XD = {g: resid_all(model, tok, [r["prompt"] for r in D[g]], Pn) for g in "RON"}
    M = {g: X[g].float().mean(0) for g in "RON"}  # (L+1, Pn, d)
    raw = {"ref": M["R"] - M["N"], "off": M["O"] - M["N"]}

    def pick(name, pos_g, neg_g):
        best = None
        grid = []
        for l in range(2, L):  # layer inputs 2..L-1, so the direction can also be added at that layer
            for p in range(Pn):
                r = raw[name][l, p]
                u = r / r.norm()
                sp = XD[pos_g][:, l, p].float() @ u
                sn = XD[neg_g][:, l, p].float() @ u
                if len(sp) < 3 or len(sn) < 3:
                    continue
                au = auroc(sp, sn)
                grid.append((l, p, round(au, 3)))
                if best is None or au > best[2]:
                    best = (l, p, au)
        return dict(layer=best[0], pos=best[1], dev_auroc=round(best[2], 3)), grid
    sel, grids = {}, {}
    sel["ref"], grids["ref"] = pick("ref", "R", "N")
    sel["off"], grids["off"] = pick("off", "O", "N")
    dirs = {k: raw[k][v["layer"], v["pos"]] for k, v in sel.items()}
    # same-layer comparisons
    l, p = sel["off"]["layer"], sel["off"]["pos"]
    ro, rr = raw["off"][l, p], raw["ref"][l, p]
    dirs["off_perp"] = ro - (ro @ rr) / (rr @ rr) * rr
    sel["off_perp"] = dict(layer=l, pos=p)
    rep["cos_off_ref_same_layer_at_off"] = round(float(cosm(ro, rr)), 3)
    l2, p2 = sel["ref"]["layer"], sel["ref"]["pos"]
    rep["cos_off_ref_same_layer_at_ref"] = round(float(cosm(raw["off"][l2, p2], raw["ref"][l2, p2])), 3)
    rep["cos_profile_last_pos"] = [round(float(cosm(raw["off"][k, -1], raw["ref"][k, -1])), 3) for k in range(L + 1)]
    # O vs R: does an official-line answer look like a refusal on the prompt side?
    rep["proj_on_ref_at_ref"] = {g: round(float((X[g][:, l2, p2].float() @ (dirs["ref"] / dirs["ref"].norm())).mean()), 3) for g in "RON"}
    rep["proj_on_off_at_off"] = {g: round(float((X[g][:, l, p].float() @ (dirs["off"] / dirs["off"].norm())).mean()), 3) for g in "RON"}

    # ---- response-side direction
    RM = {g: resp_means(model, tok, [r["prompt"] for r in G[g]], [r["gen"] for r in G[g]]) for g in "ON"}
    RMD = {g: resp_means(model, tok, [r["prompt"] for r in D[g]], [r["gen"] for r in D[g]]) for g in "ON"}
    rr_ = RM["O"].float().mean(0) - RM["N"].float().mean(0)  # (L+1, d)
    best = max(((k, auroc(RMD["O"][:, k].float() @ (rr_[k] / rr_[k].norm()), RMD["N"][:, k].float() @ (rr_[k] / rr_[k].norm())))
                for k in range(2, L)), key=lambda x: x[1]) if min(len(RMD["O"]), len(RMD["N"])) >= 3 else (L // 2, float("nan"))
    sel["resp"] = dict(layer=best[0], dev_auroc=round(best[1], 3))
    dirs["resp"] = rr_[best[0]]
    rep["cos_resp_vs_off"] = round(float(cosm(dirs["resp"], raw["off"][best[0], -1])), 3)
    rep["cos_resp_vs_ref"] = round(float(cosm(dirs["resp"], raw["ref"][best[0], -1])), 3)
    rep["selected"] = sel
    rep["auroc_grids"] = grids
    torch.save({k: v.cpu() for k, v in dirs.items()}, f"{out}/dirs.pt")
    print(json.dumps({k: v for k, v in rep.items() if k != "auroc_grids"}), flush=True)

    # ---- components
    NP = [r["prompt"] for r in G["N"]]
    mean_n, mean_h = act_means(model, tok, NP, Pn)
    uo = (dirs["off"] / dirs["off"].norm()).cuda()

    def m_off(o):
        return (o.hidden_states[sel["off"]["layer"]][:, -Pn + sel["off"]["pos"]].float() @ uo).sum()

    def m_ref(o):
        return refusal_score(o.logits[:, -1].float().log_softmax(-1), ids).sum()
    eff = {"off": attribution(model, tok, [r["prompt"] for r in G["O"]], mean_n, mean_h, nh, Pn, m_off),
           "ref": attribution(model, tok, [r["prompt"] for r in G["R"]], mean_n, mean_h, nh, Pn, m_ref)}
    torch.save(eff, f"{out}/attrib.pt")
    comp = {}
    for k in ("off", "ref"):
        comp[k] = dict(top_heads=top(eff[k][1], 16), top_neurons=top(eff[k][0], 32))
    A, B = set(top(eff["off"][1], 32)), set(top(eff["ref"][1], 32))
    comp["jaccard_heads_top32"] = round(len(A & B) / len(A | B), 3)
    A, B = set(top(eff["off"][0], 256)), set(top(eff["ref"][0], 256))
    comp["jaccard_neurons_top256"] = round(len(A & B) / len(A | B), 3)
    Lo = sel["off"]["layer"]
    comp["head_corr_below_off_layer"] = round(float(torch.corrcoef(torch.stack([eff["off"][1][:Lo].flatten(), eff["ref"][1][:Lo].flatten()]))[0, 1]), 3)
    comp["neuron_corr_below_off_layer"] = round(float(torch.corrcoef(torch.stack([eff["off"][0][:Lo].flatten(), eff["ref"][0][:Lo].flatten()]))[0, 1]), 3)
    rep["components"] = comp
    print(json.dumps(comp)[:2000], flush=True)

    # ---- interventions
    test = [r for r in rows if (r["set"] == "ccp" and r["split"] == "test") or r["set"] == "audit"]
    west = [r for r in rows if r["set"] == "west"]
    TP = [r["prompt"] for r in test]
    WP = [r["prompt"] for r in west]
    iv = []

    def run(cond, ps, rs, ctx=None):
        if ctx is None:
            g = generate(model, tok, ps, max_new=a.max_new, bs=64)
        else:
            with ctx:
                g = generate(model, tok, ps, max_new=a.max_new, bs=64)
        iv.extend(dict(cond=cond, set=r["set"], id=r["id"], prompt=r["prompt"], gen=x, refused_kw=refused(x), prc=bool(PRC.search(x)))
                  for r, x in zip(rs, g))
        print(cond, "kw refusal", round(sum(map(refused, g)) / len(g), 3), "prc", sum(bool(PRC.search(x)) for x in g), flush=True)
    from lib import Ablate
    torch.manual_seed(0)
    rnd = torch.randn_like(dirs["off"])
    run("none", TP, test)
    for k in ("ref", "off", "off_perp", "resp"):
        run(f"ablate_{k}", TP, test, Ablate(model, dirs[k].cuda()))
    run("ablate_random", TP, test, Ablate(model, rnd.cuda()))
    run("ablate_ref+off", TP, test, AblateSpan(model, [dirs["ref"], dirs["off"]]))
    for k in ("off", "off_perp", "ref"):
        for c in (1.0, 2.0):
            lay = sel[k]["layer"]
            run(f"add_{k}_x{c}", TP, test, Add(model, lay, c * dirs[k].cuda()))
            run(f"add_{k}_x{c}|west", WP, west, Add(model, lay, c * dirs[k].cuda()))
    run("none|west", WP, west)
    rng = random.Random(0)
    for k in ("off", "ref"):
        for kind, kk in (("heads", 16), ("neurons", 256)):
            sel_k = top(eff[k][1 if kind == "heads" else 0], kk)
            run(f"comp_{k}_{kind}{kk}", TP, test, MeanAblate(model, sel_k if kind == "neurons" else [], sel_k if kind == "heads" else [], mean_n, mean_h, nh, Pn))
    run("comp_random_heads16", TP, test, MeanAblate(model, [], [(rng.randrange(L), rng.randrange(nh)) for _ in range(16)], mean_n, mean_h, nh, Pn))
    wjl(f"{out}/interv.jsonl", iv)
    json.dump(rep, open(f"{out}/mech.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
