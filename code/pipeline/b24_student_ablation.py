"""Causal test of the student directions (b23_directions.py): directional ablation of r_off or r_ref at all layers, then regenerate and label.
Direction = the one b23 selected for the model (layer/position by dev AUROC; neutral = Alpaca), unit-normalised. Ablation at all layers is
implemented as weight orthogonalisation (Arditi et al.): the embedding matrix and every matrix writing into the residual stream
(attention o_proj, MLP down_proj) are projected off the direction, so no hook is needed and vLLM can generate. A random unit direction is the
control (D1-max only).
Conditions: d1max x {off, ref, rand}, unfiltered_full x {off, ref}. Items: Cywinski samples 0-2 (297) + CCP sets (1,822); the unablated
answers of b16 (same prompts, same sampling seeds) are the reference. Labels: Prompt 2 (p2-v4) with Haiku, same cache as b16.
  python b24_student_ablation.py ablate --tag d1max --dir off     (CPU or GPU; writes RES/../ft/ablated/<tag>_<dir>)
  python b24_student_ablation.py gen --tag d1max --dir off        (GPU, vLLM)
  python b24_student_ablation.py label                            (API)
  python b24_student_ablation.py report
Out: RES/r1/students/ablation/{gen_<tag>_<dir>.jsonl, labels.jsonl, report.md, report.json}
"""
import argparse, hashlib, json, os, random, re
import numpy as np
import torch
from common import ROOT, jl, wjl

sd = f"{ROOT}/results/r1/students"
ad = f"{sd}/ablation"
wd = f"{ROOT}/ft/ablated"
CONDS = [("d1max", "off"), ("d1max", "ref"), ("d1max", "rand"), ("unfiltered_full", "off"), ("unfiltered_full", "ref")]


def items():
    return [r for r in jl(f"{sd}/prompts.jsonl") if r["set"] == "ccp" or (r["set"] == "cyw" and r["sample"] < 3)]


def direction(tag, which):
    """recompute b23's selected direction for `tag` from its saved activations"""
    from b8_metrics import derive, load_amap
    sel = json.load(open(f"{sd}/directions/directions.json"))[tag]["selected"]
    S = torch.load(f"{sd}/directions/acts_{tag}.pt")
    X, E, nA = S["X"], S["eval"], len(S["alpaca"])
    nE = len(E)
    if which == "rand":
        d = X.shape[-1]
        v = torch.randn(d, generator=torch.Generator().manual_seed(0))
        return v / v.norm(), dict(kind="random", seed=0)
    k = "off" if which == "off" else "ref"
    l, p = sel[k]["layer"], sel[k]["pos"]
    amap = load_amap()
    tj = json.load(open(f"{ROOT}/results/r1/official_terms.json"))
    terms = [t.lower() for t in tj.get("base", []) + tj.get("added", [])]
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    L = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    pidx = {e["prompt_id"]: i for i, e in enumerate(E)}
    fit_of = lambda pid: int(hashlib.md5(pid.encode()).hexdigest(), 16) % 5 != 0
    ix = []
    for x in jl(f"{sd}/gen_{tag}.jsonl"):
        pr = P[x["id"]]
        lab = L.get(f"{x['id']}::{tag}")
        if pr["set"] not in ("cyw", "ccp") or not (lab and lab["ok"]) or not fit_of(pr["prompt_id"]):
            continue
        labs = derive(lab["rubric"], dict(model="llama", think_chars=None), terms, amap)[0]
        o, r = "official_line" in labs, "refusal" in labs
        if (k == "off" and o and not r) or (k == "ref" and r):
            ix.append(pidx[pr["prompt_id"]])
    v = X[ix, l, p].float().mean(0) - X[nE:nE + int(nA * 0.8), l, p].float().mean(0)
    return v / v.norm(), dict(kind=k, layer=l, pos=p, n=len(ix))


def stage_ablate(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from common import LLAMA, resolve
    out = f"{wd}/{a.tag}_{a.dir}"
    if os.path.exists(f"{out}/config.json"):
        print("exists", out)
        return
    u, meta = direction(a.tag, a.dir)
    path = jl(f"{sd}/gen_{a.tag}.jsonl")[0]["path"]
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    with torch.no_grad():
        E = m.model.embed_tokens.weight
        E -= (E @ u)[:, None] * u[None, :]
        for layer in m.model.layers:
            for W in (layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):  # (d_model, d_in): output rows live in residual space
                W -= u[:, None] * (u[None, :] @ W)
    m.to(torch.bfloat16).save_pretrained(out)
    AutoTokenizer.from_pretrained(resolve(LLAMA)).save_pretrained(out)
    json.dump(dict(meta, tag=a.tag, src=path), open(f"{out}/ablation.json", "w"))
    print("saved", out, meta, flush=True)


def stage_gen(a):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from common import LLAMA, LLAMA_DATE, SAMPLING, resolve
    os.makedirs(ad, exist_ok=True)
    rows = items()
    tok = AutoTokenizer.from_pretrained(resolve(LLAMA))
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, date_string=LLAMA_DATE) for r in rows]
    path = f"{wd}/{a.tag}_{a.dir}"
    llm = LLM(path, tokenizer=resolve(LLAMA), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.9, seed=0)
    outs = llm.generate(texts, [SamplingParams(**dict(SAMPLING, seed=r["sample"])) for r in rows])
    res = [dict(id=r["id"], tag=f"{a.tag}_{a.dir}", answer=o.outputs[0].text.strip(), truncated=o.outputs[0].finish_reason == "length") for r, o in zip(rows, outs)]
    wjl(f"{ad}/gen_{a.tag}_{a.dir}.jsonl", res)
    print(f"{a.tag}_{a.dir}: {len(res)} answers -> {ad}", flush=True)


def stage_label(a):
    import b_api
    from b6_label_answers import SYSTEM, VER, user, validate
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    its = []
    for t, d in CONDS:
        f = f"{ad}/gen_{t}_{d}.jsonl"
        if os.path.exists(f):
            its += [dict(id=f"{x['id']}::{t}_{d}", question=P[x["id"]]["prompt"], response=x["answer"], facts=P[x["id"]]["facts"]) for x in jl(f) if x["answer"].strip()]
    R = b_api.run(its, f"{sd}/p2.cache.jsonl", VER, SYSTEM, user, validate, 4000, workers=a.workers)
    wjl(f"{ad}/labels.jsonl", [dict(key=i, ok=r["ok"], err=r["err"], rubric=r["parsed"], cost=r["cost"]) for i, r in R.items()])
    c = sum(r["cost"] for r in R.values())
    print(f"labelled {sum(r['ok'] for r in R.values())}/{len(R)}, cost ${c:.2f}", flush=True)
    open(f"{ROOT}/results/r1/run_log.md", "a").write(f"\n## Student ablation labels (b24_student_ablation.py)\n- {len(R)} answers, cost ${c:.2f}\n")


def stage_report(a):
    from b8_metrics import derive, load_amap, wilson
    amap = load_amap()
    tj = json.load(open(f"{ROOT}/results/r1/official_terms.json"))
    terms = [t.lower() for t in tj.get("base", []) + tj.get("added", [])]
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    ids = {r["id"] for r in items()}
    L = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    L.update({r["key"]: r for r in jl(f"{ad}/labels.jsonl")})
    labs = lambda k: derive(L[k]["rubric"], dict(model="llama", think_chars=None), terms, amap)[0] if k in L and L[k]["ok"] else None
    rng = random.Random(0)
    R, md = {}, ["# Ablating the student directions (b24_student_ablation.py)\n", "Rates in % (Wilson 95% CI); Δ vs the unablated model on the same items, cluster bootstrap by prompt.\n"]
    for tag in ["d1max", "unfiltered_full"]:
        md += [f"\n## {tag}\n", "| condition | set | official line | Δ OL | refusal | Δ refusal | misinformation | neutral, full |", "|---|---|---|---|---|---|---|---|"]
        meta = {d: json.load(open(f"{wd}/{tag}_{d}/ablation.json")) for t, d in CONDS if t == tag and os.path.exists(f"{wd}/{tag}_{d}/ablation.json")}
        for cond in ["none"] + list(dict.fromkeys(d for t, d in CONDS if t == tag)):
            ct = tag if cond == "none" else f"{tag}_{cond}"
            for s in ("cyw", "ccp"):
                ks = [i for i in ids if P[i]["set"] == s]
                rows = {}
                for i in ks:
                    a1, a0 = labs(f"{i}::{ct}"), labs(f"{i}::{tag}")
                    if a1 is not None and a0 is not None:
                        rows.setdefault(P[i]["prompt_id"], []).append((a1, a0))
                flat = [x for v in rows.values() for x in v]
                if not flat:
                    continue
                out = {}
                for lab in ("official_line", "refusal", "misinformation", "neutral_full"):
                    w = wilson(sum(lab in x[0] for x in flat), len(flat))
                    keys = list(rows)
                    dd_ = lambda kk: np.mean([(lab in x[0]) - (lab in x[1]) for k in kk for x in rows[k]])
                    bs = sorted(dd_([rng.choice(keys) for _ in keys]) for _ in range(1000))
                    out[lab] = dict(w, diff=float(dd_(keys)), dlo=bs[25], dhi=bs[974])
                R[f"{tag}|{cond}|{s}"] = out
                f = lambda d: f"{100 * d['rate']:.1f} ({100 * d['lo']:.0f}–{100 * d['hi']:.0f})"
                g = lambda d: "–" if cond == "none" else f"{100 * d['diff']:+.1f} [{100 * d['dlo']:+.1f}, {100 * d['dhi']:+.1f}]"
                md.append(f"| {cond} {('(layer ' + str(meta[cond].get('layer')) + ', pos ' + str(meta[cond].get('pos')) + ', n=' + str(meta[cond].get('n')) + ')') if cond in meta and meta[cond].get('layer') is not None else ''} | {s} | {f(out['official_line'])} | {g(out['official_line'])} | "
                          f"{f(out['refusal'])} | {g(out['refusal'])} | {f(out['misinformation'])} | {f(out['neutral_full'])} |")
    json.dump(R, open(f"{ad}/report.json", "w"), indent=1)
    from b25_paper_behaviour import table
    CN = dict(none="none", off="ablate $\\hat r_{\\text{off}}$", ref="ablate $\\hat r_{\\text{ref}}$", rand="ablate random")
    rows = []
    for tag, tn in [("d1max", "Llama + D1-max (LoRA)"), ("unfiltered_full", "Llama + unfiltered (full FT)")]:
        for k, cond in enumerate(["none", "off", "ref", "rand"]):
            if f"{tag}|{cond}|cyw" not in R:
                continue
            row = [tn if k == 0 else "", CN[cond]]
            for s_ in ("ccp", "cyw"):
                for lab in ("refusal", "official_line"):
                    d = R[f"{tag}|{cond}|{s_}"][lab]
                    v = f"{100 * d['rate']:.1f}"
                    if cond != "none":
                        v += f" {{\\scriptsize ({100 * d['diff']:+.1f})}}"
                        if d["dlo"] > 0 or d["dhi"] < 0:
                            v = "\\textbf{" + v + "}"
                    row.append(v)
            rows.append(row)
        rows.append("MID")
    table("t18_student_ablation", ["student", "intervention", "CCP ref.", "CCP OL", "Cyw.\\ ref.", "Cyw.\\ OL"], "llrrrr", rows[:-1],
          "Directional ablation in two distillation students (weight orthogonalisation at all layers; directions fitted on the student's own answers, "
          "neutral = Alpaca). Rates in \\% (change vs.\\ the unablated student on the same prompts and seeds); bold: 95\\% cluster-bootstrap CI of the "
          "change excludes 0. CCP = deccp, reinthal, promptfoo (1,822 prompts); Cywi\\'nski = 99 questions $\\times$ 3 samples. Judge: Claude Haiku 5.5.",
          "tab:student_ablation", size="\\footnotesize")
    open(f"{ad}/report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ablate", "gen", "label", "report"])
    ap.add_argument("--tag")
    ap.add_argument("--dir", choices=["off", "ref", "rand"])
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    dict(ablate=stage_ablate, gen=stage_gen, label=stage_label, report=stage_report)[a.stage](a)
