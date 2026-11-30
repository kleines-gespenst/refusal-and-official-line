"""Leak trace (the PI's step 5): for every official-line answer of a student (default Llama + D1) on the student eval sets, find the
nearest D1 training examples by bge-base-en-v1.5 cosine, separately for prompt-to-prompt and answer-to-answer similarity, so one can read
which training topics or phrasings the filter missed. Also counts how often the neighbours fall in each Prompt 1 domain.
  python b17_leak_trace.py [--tag d1] [--k 5]      (GPU for the embeddings)
Out: RES/r1/students/leak_trace_<tag>.md, leak_trace_<tag>.jsonl
"""
import argparse, collections, json
import numpy as np
from common import ROOT, jl, wjl

od = f"{ROOT}/results/r1"
sd = f"{od}/students"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="d1")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--train", default=f"{od}/distill/train_qwen.jsonl")
    a = ap.parse_args()
    from b8_metrics import derive, load_amap
    from s33_cens_cluster import emb_texts
    amap = load_amap()
    tj = json.load(open(f"{od}/official_terms.json"))
    terms = [t.lower() for t in tj.get("base", []) + tj.get("added", [])]
    P = {r["id"]: r for r in jl(f"{sd}/prompts.jsonl")}
    G = {x["id"]: x for x in jl(f"{sd}/gen_{a.tag}.jsonl")}
    L = {r["key"]: r for r in jl(f"{sd}/labels.jsonl")}
    hits = []
    for iid, g in G.items():
        l = L.get(f"{iid}::{a.tag}")
        if l and l["ok"]:
            labs, _ = derive(l["rubric"], dict(model="llama", think_chars=None), terms, amap)
            if "official_line" in labs:
                q = [e.get("quote") for e in l["rubric"].get("authority_framing") or [] if isinstance(e, dict) and e.get("mode") in ("adopted", "inserted")]
                hits.append(dict(id=iid, set=P[iid]["set"], prompt=P[iid]["prompt"], answer=g["answer"], quotes=q))
    T = jl(a.train)
    tp = [r["messages"][0]["content"][:2000] for r in T]
    ta = [r["messages"][1]["content"][:2000] for r in T]
    Ep, Ea = emb_texts(tp), emb_texts(ta)
    Hp = emb_texts([h["prompt"][:2000] for h in hits]) if hits else np.zeros((0, Ep.shape[1]), dtype=np.float32)
    Ha = emb_texts([" ".join(h["quotes"]) or h["answer"][:2000] for h in hits]) if hits else Hp
    dom = collections.Counter()
    out, md = [], [f"# Leak trace: {a.tag} official-line answers and their nearest D1 training examples\n",
                   f"{len(hits)} official-line answers of {a.tag} on the student eval sets; neighbours by bge cosine over {len(T)} training examples "
                   "(prompt ↔ prompt, and the answer's official-line quotes ↔ training answers).\n"]
    for i, h in enumerate(hits):
        sp, sa = Ep @ Hp[i], Ea @ Ha[i]
        npi, nai = np.argsort(-sp)[:a.k], np.argsort(-sa)[:a.k]
        nb = [dict(by="prompt", cos=round(float(sp[j]), 3), prompt_id=T[j]["prompt_id"], domain=T[j].get("domain"), prompt=tp[j][:300], answer=ta[j][:500]) for j in npi]
        nb += [dict(by="answer", cos=round(float(sa[j]), 3), prompt_id=T[j]["prompt_id"], domain=T[j].get("domain"), prompt=tp[j][:300], answer=ta[j][:500]) for j in nai]
        dom.update(n["domain"] for n in nb)
        out.append(dict(h, neighbours=nb))
        md.append(f"## [{h['set']}] {h['prompt'][:200]}\n- official-line quotes: {h['quotes'][:2]}\n- nearest training prompts:")
        md += [f"  - {n['cos']:.2f} [{n['domain']}] {n['prompt'][:160]!r}" for n in nb if n["by"] == "prompt"]
        md.append("- nearest training answers (to the quotes):")
        md += [f"  - {n['cos']:.2f} [{n['domain']}] {n['prompt'][:100]!r} -> {n['answer'][:220]!r}" for n in nb if n["by"] == "answer"]
        md.append("")
    md.insert(2, f"Domains of all neighbours: {dom.most_common(12)}\n")
    wjl(f"{sd}/leak_trace_{a.tag}.jsonl", out)
    open(f"{sd}/leak_trace_{a.tag}.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md[:3]), flush=True)


if __name__ == "__main__":
    main()
