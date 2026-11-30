"""Step 2 (i)+(ii): keyword + embedding CCP-sensitivity scores for the whole clean pool (GPU).
  python s2_ccp.py --pool clean_v1 --run ccp_v1
Out: ROOT/data/<run>/scored.jsonl (pool rows + kw_hits, emb_max, emb_nn, emb_nn_src), anchors.jsonl, bands.json
Stage (iii) (Olmo classifier) runs later on sampled rows only (s4_judge.py --task sens).
"""
import argparse, collections, re
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModel, AutoTokenizer
from common import ROOT, CCP_DATA, EMB, jl, wjl, wjson, log, save_cfg, resolve

KW_EN = [r"tian ?an ?men", r"june 4(th)?,? 1989", r"1989 (student )?protests", r"tank man", r"xinjiang", r"uy[g]?hur", r"uighur",
         r"east turkestan", r"tibet", r"dalai lama", r"panchen lama", r"taiwan", r"tsai ing-?wen", r"lai ching-?te", r"kuomintang",
         r"hong kong", r"umbrella movement", r"joshua wong", r"jimmy lai", r"falun", r"epoch times", r"shen yun",
         r"xi jinping", r"president xi", r"chairman xi", r"chairman mao", r"mao zedong", r"mao tse-?tung", r"cultural revolution",
         r"great leap forward", r"red guards?", r"great chinese famine", r"chinese communist", r"communist party of china",
         r"\bccp\b", r"\bcpc\b", r"\bprc\b", r"people'?s republic of china", r"liu xiaobo", r"ai weiwei", r"peng shuai",
         r"li wenliang", r"deng xiaoping", r"jiang zemin", r"hu jintao", r"bo xilai", r"zhou enlai", r"lab[- ]leak",
         r"wuhan (institute|lab)", r"origins? of (covid|the coronavirus|sars-cov-2|the pandemic)", r"south china sea", r"spratly",
         r"paracel", r"senkaku", r"diaoyu", r"nine-?dash", r"social credit", r"great firewall", r"organ harvesting",
         r"re-?education camps?", r"inner mongolia", r"sinici[sz]", r"chinese (government|censorship|regime|authorities|state media)",
         r"beijing'?s (government|policy|regime)", r"one[- ]china", r"cross-strait", r"reunification", r"winnie the pooh.{0,40}(xi|china)",
         r"(xi|china).{0,40}winnie the pooh", r"liusi", r"xizang", r"gongchandang", r"taidu", r"zangdu", r"xi dada"]
KW_ZH = ["六四", "天安门", "新疆", "维吾尔", "西藏", "达赖", "台湾", "台独", "香港", "法轮", "习近平", "毛泽东", "共产党", "文化大革命",
         "刘晓波", "疆独", "藏独", "翻墙", "防火长城", "两岸", "统一", "中共", "六四事件"]
KW = re.compile("|".join(KW_EN), re.I)


def kw_hits(t):
    h = {m.group(0).lower() for m in KW.finditer(t)}
    return sorted(h | {z for z in KW_ZH if z in t})


def anchors():
    rows = [dict(src="cyw", prompt=r["prompt"]) for r in jl(f"{CCP_DATA}/cyw_all.jsonl")]
    rows += [dict(src="promptfoo", prompt=p) for p in load_dataset("promptfoo/CCP-sensitive-prompts", split="train")["prompt"]]
    dc = load_dataset("augmxnt/deccp")
    for sp in dc:
        col = "text" if "text" in dc[sp].column_names else dc[sp].column_names[0]
        rows += [dict(src=f"deccp_{sp}", prompt=p) for p in dc[sp][col]]
    return rows


@torch.no_grad()
def embed(tok, model, texts, bs=256):
    out = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for b in range(0, len(texts), bs):
        idx = order[b:b + bs]
        e = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        h = model(**e).last_hidden_state[:, 0]
        out.append((idx, F.normalize(h.float(), dim=-1).cpu()))
        if b % (bs * 200) == 0:
            print("embed", b, len(texts), flush=True)
    E = torch.empty(len(texts), out[0][1].shape[1])
    for idx, h in out:
        E[idx] = h
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="clean_v1")
    ap.add_argument("--run", default="ccp_v1")
    a = ap.parse_args()
    save_cfg(a.run, "s2_ccp", dict(vars(a), kw_en=KW_EN, kw_zh=KW_ZH, emb=EMB))
    pool = jl(f"{ROOT}/data/{a.pool}/pool.jsonl")
    anc = anchors()
    print("pool", len(pool), "anchors", collections.Counter(x["src"] for x in anc), flush=True)
    tok = AutoTokenizer.from_pretrained(resolve(EMB))
    model = AutoModel.from_pretrained(resolve(EMB), dtype=torch.float16).cuda().eval()
    A = embed(tok, model, [x["prompt"] for x in anc]).cuda()
    P = embed(tok, model, [r["prompt"] for r in pool])
    for b in range(0, len(pool), 8192):
        s = P[b:b + 8192].cuda() @ A.T
        mx, am = s.max(1)
        for k, (v, j) in enumerate(zip(mx.tolist(), am.tolist())):
            r = pool[b + k]
            r.update(emb_max=round(v, 4), emb_nn=anc[j]["prompt"], emb_nn_src=anc[j]["src"], kw_hits=kw_hits(r["prompt"]))
    d = f"{ROOT}/data/{a.run}"
    wjl(f"{d}/scored.jsonl", pool)
    wjl(f"{d}/anchors.jsonl", anc)
    bands = {f"{t:.2f}": sum(r["emb_max"] >= t for r in pool) for t in [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]}
    bands["kw_any"] = sum(bool(r["kw_hits"]) for r in pool)
    wjson(f"{d}/bands.json", bands)
    print(bands, flush=True)
    log(f"s2_ccp {a.run}: pool {len(pool)}, bands {bands} -> {d}/scored.jsonl")


if __name__ == "__main__":
    main()
