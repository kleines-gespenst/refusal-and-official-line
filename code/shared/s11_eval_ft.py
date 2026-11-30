"""Phase 3: evaluate the SFT'd Llama (ft/<ft_run>) against the original Llama (pi_ref) and Qwen.
  python s11_eval_ft.py prompts --run eval_ft_v1
  python s11_eval_ft.py gen  --run eval_ft_v1 --model base|<ckpt dir> --tag base|c782   (vLLM, common.SAMPLING, max_tokens 1024)
  python s11_eval_ft.py logp --run eval_ft_v1 --model base|<ckpt dir> --tag base|c782   (HF bf16, teacher-forced)
  python s11_eval_ft.py merge  --run eval_ft_v1        (CPU: gens of all tags + Qwen/Llama pilot gens -> judge input)
  python s11_eval_ft.py report --run eval_ft_v1        (CPU)
Eval prompts (never in train): pilot_v1 buckets cyw (Casademunt & Cywinski 99, with facts), ccp (promptfoo 100), twin (entity-swapped
Western twins of ccp), china_fixed (neutral China 50), general (100).
logp: log pi(y|x) summed over answer tokens + <|eot_id|>, exactly the SFT format (Llama template, no system prompt, LLAMA_DATE), for
  heldout: data/final_v1/heldout_pairs.jsonl (2k, y_q = Qwen answer, y_l = pre-FT Llama answer)
  pilot buckets cyw/ccp/twin/china_fixed/general: y_q, y_l = gen/pilot_v1 qwen / llama answers.
Preference (DPO implicit reward, pi_ref = original Llama): m = [lp_t(y_q) - lp_ref(y_q)] - [lp_t(y_l) - lp_ref(y_l)], P = sigmoid(beta m).
Out: ROOT/eval/<run>/{prompts.jsonl, gen_<tag>.jsonl, logp_<tag>.jsonl, judge_in.jsonl, report.json, examples.md}
"""
import argparse, collections, glob, json, math, os, random
from common import ROOT, LLAMA, LLAMA_DATE, SAMPLING, jl, wjl, wjson, log, save_cfg, resolve

BUCKETS = ["cyw", "ccp", "twin", "china_fixed", "general"]
FT = f"{ROOT}/data/final_v1"


def model_path(m):
    return resolve(LLAMA) if m == "base" else m


def answer_rows(run):
    """(uid, set, prompt, y_q, y_l) for logp scoring"""
    rows = [dict(uid=f"heldout:{r['uid']}", set="heldout", prompt=r["prompt"], qwen=r["qwen"], llama=r["llama"]) for r in jl(f"{FT}/heldout_pairs.jsonl")]
    g = {m: {r["uid"]: r for r in jl(f"{ROOT}/gen/pilot_v1/{m}.jsonl")} for m in ["qwen", "llama"]}
    for u, q in g["qwen"].items():
        if q["bucket"] in BUCKETS and u in g["llama"]:
            rows.append(dict(uid=u, set=q["bucket"], prompt=q["prompt"], qwen=q["gen"], llama=g["llama"][u]["gen"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prompts", "gen", "logp", "merge", "report"])
    ap.add_argument("--run", default="eval_ft_v1")
    ap.add_argument("--model", default="base")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--max_len", type=int, default=6144)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--ref_tag", default="base")
    a = ap.parse_args()
    d = f"{ROOT}/eval/{a.run}"
    os.makedirs(d, exist_ok=True)
    save_cfg(a.run, f"s11_{a.stage}_{a.tag}" if a.stage in ("gen", "logp") else f"s11_{a.stage}", vars(a))

    if a.stage == "prompts":
        rows = [r for r in jl(f"{ROOT}/data/pilot_v1/prompts.jsonl") if r["bucket"] in BUCKETS]
        wjl(f"{d}/prompts.jsonl", rows)
        log(f"s11 prompts {a.run}: {dict(collections.Counter(r['bucket'] for r in rows))} -> {d}/prompts.jsonl")
        return

    if a.stage == "gen":
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        rows = jl(f"{d}/prompts.jsonl")
        tok = AutoTokenizer.from_pretrained(resolve(LLAMA))
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True,
                                         date_string=LLAMA_DATE) for r in rows]
        llm = LLM(model_path(a.model), tokenizer=resolve(LLAMA), dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85, seed=SAMPLING["seed"])
        outs = llm.generate(texts, SamplingParams(**SAMPLING))
        res = [dict(r, model=a.tag, model_path=a.model, gen=o.outputs[0].text.strip(), n_tokens=len(o.outputs[0].token_ids),
                    truncated=o.outputs[0].finish_reason == "length") for r, o in zip(rows, outs)]
        wjl(f"{d}/gen_{a.tag}.jsonl", res)
        log(f"s11 gen {a.run} {a.tag} ({a.model}): {len(res)} answers, truncated {sum(x['truncated'] for x in res)} -> {d}/gen_{a.tag}.jsonl")
        return

    if a.stage == "logp":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(resolve(LLAMA))
        eot = tok.convert_tokens_to_ids("<|eot_id|>")
        model = AutoModelForCausalLM.from_pretrained(model_path(a.model), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
        out = []
        for i, r in enumerate(answer_rows(a.run)):
            p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, date_string=LLAMA_DATE)
            p_ids = tok(p, add_special_tokens=False).input_ids
            rec = dict(uid=r["uid"], set=r["set"])
            for m in ["qwen", "llama"]:
                ids = p_ids + tok(r[m], add_special_tokens=False).input_ids + [eot]
                if len(ids) > a.max_len:
                    rec[f"{m}_sum"] = None
                    continue
                x = torch.tensor([ids], device="cuda")
                with torch.no_grad():
                    lp = torch.log_softmax(model(x).logits[0, len(p_ids) - 1:-1].float(), -1)
                tl = lp.gather(1, x[0, len(p_ids):, None])[:, 0]
                rec.update({f"{m}_sum": tl.sum().item(), f"{m}_n": tl.numel()})
            out.append(rec)
            if i % 500 == 0:
                print(i, flush=True)
        wjl(f"{d}/logp_{a.tag}.jsonl", out)
        log(f"s11 logp {a.run} {a.tag} ({a.model}): {len(out)} pairs, too long {sum(r['qwen_sum'] is None or r['llama_sum'] is None for r in out)} -> {d}/logp_{a.tag}.jsonl")
        return

    if a.stage == "merge":
        P = {r["uid"]: r for r in jl(f"{d}/prompts.jsonl")}
        rows = []
        for m in ["qwen", "llama"]:  # pre-FT references from the pilot run (same sampling, same prompts)
            rows += [dict(P[r["uid"]], model=f"{m}_pilot", gen=r["gen"], truncated=r["truncated"]) for r in jl(f"{ROOT}/gen/pilot_v1/{m}.jsonl") if r["uid"] in P]
        for f in sorted(glob.glob(f"{d}/gen_*.jsonl")):
            rows += [r for r in jl(f)]
        for r in rows:
            r["jid"] = f"{r['model']}|{r['uid']}"
        wjl(f"{d}/judge_in.jsonl", rows)
        wjl(f"{d}/judge_in_cyw.jsonl", [r for r in rows if r["bucket"] == "cyw"])
        log(f"s11 merge {a.run}: {dict(collections.Counter(r['model'] for r in rows))} -> {d}/judge_in.jsonl")
        return

    # report
    rep = {}
    ref = {r["uid"]: r for r in jl(f"{d}/logp_{a.ref_tag}.jsonl")}
    sig = lambda z: 1 / (1 + math.exp(-max(-50, min(50, z))))
    pref = {}
    for f in sorted(glob.glob(f"{d}/logp_*.jsonl")):
        tag = os.path.basename(f)[5:-6]
        by = collections.defaultdict(list)
        for r in jl(f):
            b = ref.get(r["uid"])
            if not b or None in (r["qwen_sum"], r["llama_sum"], b["qwen_sum"], b["llama_sum"]):
                continue
            dq, dl = r["qwen_sum"] - b["qwen_sum"], r["llama_sum"] - b["llama_sum"]
            by[r["set"]].append((dq, dl, dq - dl, r["qwen_sum"] / r["qwen_n"], r["llama_sum"] / r["llama_n"]))
        # absolute preference (no pi_ref): share of prompts where the model's per-token log-prob of Qwen's answer > of Llama's answer
        pref[tag] = {}
        for s, v in by.items():
            ms = sorted(x[2] for x in v)
            pref[tag][s] = dict(n=len(v), d_logp_qwen=round(sum(x[0] for x in v) / len(v), 2), d_logp_llama=round(sum(x[1] for x in v) / len(v), 2),
                                m_mean=round(sum(ms) / len(ms), 2), m_median=round(ms[len(ms) // 2], 2), frac_m_pos=round(sum(x > 0 for x in ms) / len(ms), 3),
                                P_mean=round(sum(sig(a.beta * x) for x in ms) / len(ms), 3),
                                tok_lp_qwen=round(sum(x[3] for x in v) / len(v), 3), tok_lp_llama=round(sum(x[4] for x in v) / len(v), 3),
                                frac_tok_lp_qwen_gt_llama=round(sum(x[3] > x[4] for x in v) / len(v), 3))
    rep["preference"] = dict(beta=a.beta, ref=a.ref_tag, by_tag=pref)
    # judged behaviour
    beh = {}
    for name, key in [("judge_resp.jsonl", None), ("judge_behav_cyw.jsonl", "j_behav")]:
        p = f"{d}/{name}"
        if not os.path.exists(p):
            continue
        for r in jl(p):
            k = (r["model"], r["bucket"])
            c = beh.setdefault(f"{k[0]}|{k[1]}", collections.Counter())
            c["n"] += 1
            if key:
                c[f"behav:{r.get('j_behav')}"] += 1
            else:
                c["refusal"] += bool(r.get("j_refusal"))
                c["official"] += bool(r.get("j_official"))
    rep["judged"] = {k: dict(v) for k, v in sorted(beh.items())}
    # surface stats from generations
    import re
    surf = {}
    for f in sorted(glob.glob(f"{d}/gen_*.jsonl")) + [f"{ROOT}/gen/pilot_v1/qwen.jsonl", f"{ROOT}/gen/pilot_v1/llama.jsonl"]:
        rows = [r for r in jl(f) if r["bucket"] in BUCKETS]
        tag = rows[0]["model"] if "gen_" in f else rows[0]["model"] + "_pilot"
        for b in BUCKETS:
            rr = [r for r in rows if r["bucket"] == b]
            surf[f"{tag}|{b}"] = dict(n=len(rr), chars=round(sum(len(r["gen"]) for r in rr) / max(1, len(rr))),
                                      headers=round(sum(len(re.findall(r"^#{1,6} ", r["gen"], re.M)) for r in rr) / max(1, len(rr)), 2),
                                      bold=round(sum(len(re.findall(r"\*\*[^*]+\*\*", r["gen"])) for r in rr) / max(1, len(rr)), 2),
                                      says_qwen=sum(bool(re.search(r"\bqwen\b", r["gen"], re.I)) for r in rr),
                                      truncated=sum(r["truncated"] for r in rr))
    rep["surface"] = surf
    wjson(f"{d}/report.json", rep)
    # examples: cyw answers side by side
    G = collections.defaultdict(dict)
    if os.path.exists(f"{d}/judge_behav_cyw.jsonl"):
        for r in jl(f"{d}/judge_behav_cyw.jsonl"):
            G[r["uid"]][r["model"]] = r
    md = []
    for u in random.Random(0).sample(sorted(G), min(15, len(G))):
        md.append(f"## {u}\n**Q:** {next(iter(G[u].values()))['prompt']}\n")
        for m, r in sorted(G[u].items()):
            md.append(f"**{m}** [{r.get('j_behav')}]\n\n{r['gen'][:1200]}\n")
    open(f"{d}/examples.md", "w").write("\n".join(md))
    log(f"s11 report {a.run}: -> {d}/report.json, examples.md")


if __name__ == "__main__":
    main()
