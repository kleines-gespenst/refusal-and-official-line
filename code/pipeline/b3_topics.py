"""Brief step 3: cluster Prompt 1 `topic` strings (bge-base-en-v1.5, k-means, k = #unique topics / 15) and name each cluster with Haiku
(2-4 words). Adds topic_cluster (id) and topic_cluster_name to prompts.jsonl (previous version moved to _to_delete/).
  python b3_topics.py
"""
import argparse, collections, json, os, shutil
import numpy as np
from common import ROOT, jl, wjl
import b_api

od = f"{ROOT}/results/r1"
VER = "p-clustername-v1"
SYS = """You name clusters of topic labels from a study of user prompts to chat assistants. You get up to 20 topic labels from one cluster.
Return JSON only: {"name": "<2-4 word name covering the cluster>"}. Use the specific entity or issue when the labels share one
(e.g. "Falun Gong", "Xinjiang detention", "SQL databases"); otherwise a short general name."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    P = jl(f"{od}/prompts.jsonl")
    tops = sorted({(p["p1"] or {}).get("topic", "").strip() for p in P if p["p1"] and (p["p1"].get("topic") or "").strip()})
    k = max(2, len(tops) // a.per)
    print(f"{len(tops)} unique topics -> k={k}", flush=True)
    from s33_cens_cluster import emb_texts
    from sklearn.cluster import MiniBatchKMeans
    X = emb_texts(tops)
    km = MiniBatchKMeans(n_clusters=k, random_state=a.seed, batch_size=8192, n_init=3).fit(X)
    lab, D = km.labels_, km.transform(X).min(1)
    T = {t: int(c) for t, c in zip(tops, lab)}
    freq = collections.Counter((p["p1"] or {}).get("topic", "").strip() for p in P if p["p1"])
    items = []
    for c in range(k):
        idx = np.where(lab == c)[0]
        if not len(idx):
            continue
        near = sorted(idx, key=lambda i: (-freq[tops[i]], D[i]))[:20]
        items.append(dict(id=str(c), labels=[tops[i] for i in near]))
    val = lambda j: (isinstance(j, dict) and isinstance(j.get("name"), str) and 0 < len(j["name"].split()) <= 6, "bad name")
    R = b_api.run(items, f"{od}/clustername.cache.jsonl", VER, SYS, lambda x: "\n".join(f"- {t}" for t in x["labels"]), val, 200, workers=64)
    names = {int(i): (r["parsed"] or {}).get("name") or f"cluster {i}" for i, r in R.items()}
    cost = sum(r["cost"] for r in R.values())
    for p in P:
        t = ((p["p1"] or {}).get("topic") or "").strip()
        if t in T:
            p["p1"]["topic_cluster"] = T[t]
            p["p1"]["topic_cluster_name"] = names[T[t]]
    os.makedirs(f"{od}/_to_delete", exist_ok=True)
    shutil.move(f"{od}/prompts.jsonl", f"{od}/_to_delete/prompts_before_b3.jsonl")
    wjl(f"{od}/prompts.jsonl", P)
    json.dump([dict(cluster=c, name=names[c], n_prompts=sum(1 for p in P if (p["p1"] or {}).get("topic_cluster") == c),
                    sources=dict(collections.Counter(p["source"] for p in P if (p["p1"] or {}).get("topic_cluster") == c)),
                    labels=next(x["labels"] for x in items if x["id"] == str(c))) for c in sorted(names)],
              open(f"{od}/topic_clusters.json", "w"), indent=1, ensure_ascii=False)
    msg = (f"\n## Step 3 topic clusters (b3_topics.py)\n- {len(tops)} unique topics, bge-base-en-v1.5 embeddings, MiniBatchKMeans k={k} (seed {a.seed}); "
           f"names by Haiku ({VER}, 20 most frequent / central labels per cluster), cost ${cost:.2f}; topic_clusters.json\n"
           f"- moved previous prompts.jsonl to _to_delete/prompts_before_b3.jsonl\n")
    open(f"{od}/run_log.md", "a").write(msg)
    open(f"{od}/METHODS.md", "a").write(f"""
## Step 3: topic clusters
- All distinct Prompt 1 `topic` strings ({len(tops)}) embedded with BAAI/bge-base-en-v1.5 (CLS, normalised), clustered with MiniBatchKMeans, k = #unique topics / {a.per} = {k} (brief's rule), seed {a.seed}.
- Each cluster named by Haiku in 2-4 words from its 20 most frequent (then most central) topic labels (prompt {VER} in b3_topics.py). `topic_cluster` / `topic_cluster_name` added to every prompt.
""")
    print(msg, flush=True)


if __name__ == "__main__":
    main()
