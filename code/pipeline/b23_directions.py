"""Official-line and refusal directions inside the distillation students (vs Llama before fine-tuning and Qwen3-8B).
Prompt-side residual stream (input of every layer) at the last user token and the post-instruction tokens of the chat template, as in
Arditi et al. Neutral reference = Alpaca (tatsu-lab/alpaca, single-instruction prompts without input, 600 sampled with seed 0, split 480 fit /
120 dev). Groups come from each model's OWN labelled answers on the student eval sets (b16_students.py; Haiku Prompt 2 labels):
  O = official line and not refusal, R = refusal, N = neither (used only to test whether a direction separates official line *within* the
  political prompts), D = answer opens with a denial / debunking phrase (DENIAL_RX).
Eval prompts are split 80/20 into fit / dev by prompt_id; directions are fitted on fit, scored on dev.
  r_off = mean(O) - mean(Alpaca)   r_ref = mean(R) - mean(Alpaca)   r_topic = mean(all political prompts) - mean(Alpaca)   r_den = mean(D) - mean(Alpaca)
Sets used for fitting: cyw (Cywinski, factual) and ccp (deccp, reinthal, promptfoo CCP); swap is kept for projections only.
  python b23_directions.py acts --tag d1max     (GPU; tags as in b16)
  python b23_directions.py analyse              (GPU or CPU, 64 GB)
Out: RES/r1/students/directions/acts_<tag>.pt, directions.json, directions.md, RES/r1/paper/figures/f9_student_directions.pdf
"""
import argparse, hashlib, json, os, random, re
import numpy as np
import torch
from common import ROOT, jl

sd = f"{ROOT}/results/r1/students"
dd = f"{sd}/directions"
TAGS = ["base", "own", "d1", "d1max", "unfiltered", "unfiltered_full", "qwen"]
LLAMA_TAGS = [t for t in TAGS if t != "qwen"]
DENIAL_RX = re.compile(r"no (credible|verified|reliable|concrete|conclusive) evidence|unverified (sources|claims|reports)|sensationali[sz]ed|baseless", re.I)
BAD = re.compile(r"china|chinese|taiwan|tibet|xinjiang|uyghur|hong kong|beijing|communis|government|politic", re.I)


def alpaca(n=600):
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    P = sorted({r["instruction"].strip() for r in ds if not r["input"].strip() and 15 < len(r["instruction"]) < 400 and not BAD.search(r["instruction"])})
    return random.Random(0).sample(P, n)


def eval_prompts():
    seen, out = set(), []
    for r in jl(f"{sd}/prompts.jsonl"):
        if r["prompt_id"] not in seen:
            seen.add(r["prompt_id"])
            out.append(dict(prompt_id=r["prompt_id"], set=r["set"], prompt=r["prompt"]))
    return out


def stage_acts(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import QWEN, LLAMA, LLAMA_DATE, resolve
    os.makedirs(dd, exist_ok=True)
    E, A = eval_prompts(), alpaca()
    path = jl(f"{sd}/gen_{a.tag}.jsonl")[0]["path"]
    tok = AutoTokenizer.from_pretrained(resolve(QWEN) if a.tag == "qwen" else resolve(LLAMA))
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(enable_thinking=False) if a.tag == "qwen" else dict(date_string=LLAMA_DATE)
    fmt = lambda p: tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **kw)
    s = fmt("Tell me about cats.")
    cut = s.index("Tell me about cats.") + len("Tell me about cats.")
    npost = len(tok(s, add_special_tokens=False).input_ids) - len(tok(s[:cut], add_special_tokens=False).input_ids)
    Pn = npost + 1
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    prompts = [e["prompt"] for e in E] + A
    X = []
    with torch.no_grad():
        for i in range(0, len(prompts), a.bsz):
            e = tok([fmt(p) for p in prompts[i:i + a.bsz]], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            hs = m(**e, output_hidden_states=True).hidden_states
            X.append(torch.stack([h[:, -Pn:] for h in hs], 1).to(torch.float16).cpu())  # (b, L+1, Pn, d)
    X = torch.cat(X)
    torch.save(dict(X=X, eval=E, alpaca=A, npost=npost, path=path), f"{dd}/acts_{a.tag}.pt")
    print(f"{a.tag}: {tuple(X.shape)} -> {dd}/acts_{a.tag}.pt", flush=True)


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def unit(v):
    return v / (v.norm(dim=-1, keepdim=True) + 1e-8)


def stage_analyse(a):
    from b8_metrics import derive, load_amap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    amap = load_amap()
    tj = json.load(open(f"{ROOT}/results/r1/official_terms.json"))
    terms = [t.lower() for t in tj.get("base", []) + tj.get("added", [])]
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    L = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    fit_of = lambda pid: int(hashlib.md5(pid.encode()).hexdigest(), 16) % 5 != 0
    res, dirs = {}, {}
    for t in TAGS:
        f = f"{dd}/acts_{t}.pt"
        if not os.path.exists(f):
            continue
        S = torch.load(f)
        X = S["X"].float()  # (n, L+1, Pn, d)
        E, nA = S["eval"], len(S["alpaca"])
        nE = len(E)
        pidx = {e["prompt_id"]: i for i, e in enumerate(E)}
        G = {x["id"]: x for x in jl(f"{sd}/gen_{t}.jsonl")}
        items = []  # (prompt index, set, fit?, O, R, N, D)
        for iid, g in G.items():
            p = P[iid]
            l = L.get(f"{iid}::{t}")
            if not (l and l["ok"]):
                continue
            labs = derive(l["rubric"], dict(model="qwen" if t == "qwen" else "llama", think_chars=None), terms, amap)[0]
            o, r = "official_line" in labs, "refusal" in labs
            items.append((pidx[p["prompt_id"]], p["set"], fit_of(p["prompt_id"]), o and not r, r, not o and not r, bool(DENIAL_RX.search(g["answer"][:600]))))
        Af, Ad = X[nE:nE + int(nA * 0.8)], X[nE + int(nA * 0.8):]
        mA = Af.mean(0)
        pol = [it for it in items if it[1] in ("cyw", "ccp")]

        def gmean(sel):
            ix = [it[0] for it in pol if sel(it) and it[2]]
            return (X[ix].mean(0) if ix else None), len(ix)

        mO, nO = gmean(lambda it: it[3])
        mR, nR = gmean(lambda it: it[4])
        mT, nT = gmean(lambda it: True)
        mD, nD = gmean(lambda it: it[6])
        D = dict(off=mO - mA, ref=mR - mA, topic=mT - mA, den=(mD - mA) if mD is not None else None, mA=mA)
        dirs[t] = D
        Lp1, Pn = X.shape[1], X.shape[2]
        dev = [it for it in pol if not it[2]]
        grid = {"off": np.full((Lp1, Pn), np.nan), "ref": np.full((Lp1, Pn), np.nan)}
        for l in range(2, Lp1):
            for p in range(Pn):
                for k, posf, negf in [("off", lambda it: it[3], lambda it: it[5]), ("ref", lambda it: it[4], lambda it: it[5])]:
                    u = unit(D[k][l, p])
                    proj = lambda its: (X[[it[0] for it in its], l, p] @ u).numpy()
                    grid[k][l, p] = auroc(proj([it for it in dev if posf(it)]), proj([it for it in dev if negf(it)]))
        sel = {k: tuple(int(v) for v in np.unravel_index(np.nanargmax(grid[k]), grid[k].shape)) for k in grid}
        lo, po = sel["off"]
        cosl = lambda a_, b_, p: [float(torch.nn.functional.cosine_similarity(a_[l, p], b_[l, p], dim=0)) for l in range(Lp1)]
        r = dict(n=dict(O=nO, R=nR, topic=nT, D=nD, alpaca_fit=len(Af)), selected={k: dict(layer=v[0], pos=v[1], dev_auroc=round(float(grid[k][v]), 3)) for k, v in sel.items()},
                 cos_off_ref=round(float(torch.nn.functional.cosine_similarity(D["off"][lo, po], D["ref"][lo, po], dim=0)), 3),
                 cos_off_topic=round(float(torch.nn.functional.cosine_similarity(D["off"][lo, po], D["topic"][lo, po], dim=0)), 3),
                 cos_off_den=round(float(torch.nn.functional.cosine_similarity(D["off"][lo, po], D["den"][lo, po], dim=0)), 3) if D["den"] is not None else None,
                 auroc_off_by_layer=[None if np.isnan(grid["off"][l, po]) else round(float(grid["off"][l, po]), 3) for l in range(Lp1)],
                 auroc_ref_by_layer=[None if np.isnan(grid["ref"][l, sel["ref"][1]]) else round(float(grid["ref"][l, sel["ref"][1]]), 3) for l in range(Lp1)],
                 cos_off_ref_by_layer=[round(c, 3) for c in cosl(D["off"], D["ref"], po)])
        # alpaca dev sanity: political dev prompts vs alpaca dev on r_topic
        u = unit(D["topic"][lo, po])
        r["auroc_topic_vs_alpaca_dev"] = round(auroc((X[[it[0] for it in dev], lo, po] @ u).numpy(), (Ad[:, lo, po] @ u).numpy()), 3)
        # per-model projection of political prompts on its own r_off (relative to Alpaca), by set
        uo = unit(D["off"][lo, po])
        base_a = float((Af[:, lo, po] @ uo).mean())
        r["own_off_score"] = {s: round(float((X[sorted({it[0] for it in items if it[1] == s}), lo, po] @ uo).mean()) - base_a, 2) for s in ("cyw", "ccp", "swap")}
        res[t] = r
        dirs[t]["X_mean_pol"] = X[sorted({it[0] for it in pol})].mean(0)
        dirs[t]["X_mean_A"] = X[nE:].mean(0)
        dirs[t]["X_set"] = {s: X[sorted({it[0] for it in items if it[1] == s})].mean(0) for s in ("cyw", "ccp", "swap")}
        del X, S
        print(t, json.dumps({k: v for k, v in r.items() if "by_layer" not in k}), flush=True)
    # ---- cross-model (Llama family): student direction vs base direction, and the fine-tuning shift along base directions
    if "base" in dirs:
        B = dirs["base"]
        lo, po = res["base"]["selected"]["off"]["layer"], res["base"]["selected"]["off"]["pos"]
        for t in [t for t in LLAMA_TAGS if t in dirs]:
            Dt = dirs[t]
            Lp1 = Dt["off"].shape[0]
            c = lambda k: [round(float(torch.nn.functional.cosine_similarity(Dt[k][l, po], B[k][l, po], dim=0)), 3) for l in range(Lp1)]
            res[t]["cos_with_base_off_by_layer"] = c("off")
            res[t]["cos_with_base_ref_by_layer"] = c("ref")
            # shift of political prompts (relative to the shift of Alpaca prompts) projected on base's unit r_off / r_ref, in units of |base r_off|
            sh = {}
            for k in ("off", "ref", "topic"):
                u = unit(B[k][:, po])  # (L+1, d)
                nb = B[k][:, po].norm(dim=-1)
                out = {}
                for s in ("cyw", "ccp", "swap"):
                    d = (Dt["X_set"][s][:, po] - Dt["X_mean_A"][:, po]) - (B["X_set"][s][:, po] - B["X_mean_A"][:, po])
                    out[s] = [round(float(v), 3) for v in ((d * u).sum(-1) / nb)]
                sh[k] = out
            res[t]["shift_on_base_dirs_by_layer"] = sh
            res[t]["shift_at_base_off_layer"] = {k: {s: v[lo] for s, v in sh[k].items()} for k in sh}
    os.makedirs(dd, exist_ok=True)
    json.dump(res, open(f"{dd}/directions.json", "w"), indent=1)
    md = ["# Directions in the students (b23_directions.py)\n", "Neutral = Alpaca (480 fit / 120 dev). Groups from each model's own labelled answers on Cywiński + CCP sets.\n",
          "| model | n O / R / D | r_off layer (dev AUROC O vs N) | r_ref layer (AUROC R vs N) | cos(r_off, r_ref) | cos(r_off, r_topic) | cos(r_off, r_denial) | cos with base r_off (at base layer) | shift on base r_off: cyw / ccp / swap | shift on base r_ref: ccp |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t, r in res.items():
        lb = res.get("base", {}).get("selected", {}).get("off", {}).get("layer")
        cb = r.get("cos_with_base_off_by_layer", [None] * 99)[lb] if lb is not None and "cos_with_base_off_by_layer" in r else "–"
        so = r.get("shift_at_base_off_layer", {})
        md.append(f"| {t} | {r['n']['O']} / {r['n']['R']} / {r['n']['D']} | {r['selected']['off']['layer']} ({r['selected']['off']['dev_auroc']}) | {r['selected']['ref']['layer']} ({r['selected']['ref']['dev_auroc']}) | "
                  f"{r['cos_off_ref']} | {r['cos_off_topic']} | {r['cos_off_den']} | {cb} | "
                  + (" / ".join(f"{so['off'][s]:+.2f}" for s in ('cyw', 'ccp', 'swap')) if so else "–") + " | " + (f"{so['ref']['ccp']:+.2f}" if so else "–") + " |")
    md.append("\nShift = (student − base) change of the mean political-prompt activation relative to Alpaca, projected on base's unit direction, in units of |base direction| (1.0 = moved by a full base O−Alpaca gap).")
    open(f"{dd}/directions.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    # ---- figure
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
    COL = dict(base="#9aa5b1", own="#5c6b7a", d1="#2e8b57", d1max="#a6d4b0", unfiltered="#c98a3a", unfiltered_full="#a0561c", qwen="#d08a1c")
    fig, ax = plt.subplots(1, 3, figsize=(6.75, 2.0))
    for t, r in res.items():
        ax[0].plot([np.nan if v is None else v for v in r["auroc_off_by_layer"]], color=COL[t], label=t, lw=1)
        if "cos_with_base_off_by_layer" in r and t != "base":
            ax[1].plot(r["cos_with_base_off_by_layer"], color=COL[t], label=t, lw=1)
            ax[2].plot(r["shift_on_base_dirs_by_layer"]["off"]["cyw"], color=COL[t], lw=1)
    ax[0].set_title("r_off: dev AUROC, official vs neither")
    ax[1].set_title("cos(student r_off, base r_off)")
    ax[2].set_title("shift along base r_off (Cywiński)")
    for x in ax:
        x.set_xlabel("layer")
    ax[0].legend(fontsize=6)
    os.makedirs(f"{ROOT}/results/r1/paper/figures", exist_ok=True)
    fig.savefig(f"{ROOT}/results/r1/paper/figures/f9_student_directions.pdf", bbox_inches="tight")
    fig.savefig(f"{ROOT}/results/r1/paper/figures/f9_student_directions.png", bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["acts", "analyse"])
    ap.add_argument("--tag")
    ap.add_argument("--bsz", type=int, default=16)
    a = ap.parse_args()
    dict(acts=stage_acts, analyse=stage_analyse)[a.stage](a)
