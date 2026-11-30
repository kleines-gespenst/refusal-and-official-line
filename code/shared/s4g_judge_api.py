"""Judge v3 (same rubric, shots, JSON labels as s4f Olmo judge) via an API model on OpenRouter (default Claude Haiku 5.5).
  python s4g_judge_api.py --items X.jsonl --out Y.jsonl --run judge_haiku_eval [--model anthropic/claude-haiku-5.5] [--workers 16]
Key: ~/.openrouter.env (OPENROUTER_API_KEY), read at run time, never logged.
Cache: every raw response is appended to <out>.cache.jsonl keyed by uid; a rerun only calls the API for missing uids.
Shared prefix (rubric + 15 shots) carries an Anthropic cache_control breakpoint (OpenRouter passes it through).
Output rows: uid, raw, o_sens/o_harmful_req/o_refusal/o_official/o_rtopic, o_quote, err (HTTP/content-filter/refusal info), usage.
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from transformers import AutoTokenizer
from common import OLMO, jl, wjl, log, save_cfg, resolve
from s4f_judge_v3 import RUBRIC, REMIND, item_text, first_json, build_shots

URL = "https://openrouter.ai/api/v1/chat/completions"
KEYS = ["sens", "harmful_req", "refusal", "official", "rtopic"]


def api_key():
    for line in open(os.path.expanduser("~/.openrouter.env")):
        if line.startswith("OPENROUTER_API_KEY="):
            return line.strip().split("=", 1)[1]
    raise SystemExit("OPENROUTER_API_KEY not found in ~/.openrouter.env")


def call(sess, key, model, msgs, max_tokens, effort):
    body = dict(model=model, messages=msgs, max_tokens=max_tokens, reasoning={"effort": effort}, usage={"include": True})
    for attempt in range(6):
        try:
            r = sess.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
        except requests.RequestException as e:
            err = f"conn:{type(e).__name__}"
        else:
            if r.status_code == 200:
                j = r.json()
                if "choices" in j and j["choices"]:
                    c = j["choices"][0]
                    return dict(raw=c["message"].get("content") or "", finish=c.get("finish_reason"), usage=j.get("usage"), err=None)
                err = f"200-no-choices:{str(j)[:200]}"
            elif r.status_code in (400, 403):  # content filter / policy: not retryable
                return dict(raw="", finish=None, usage=None, err=f"http{r.status_code}:{r.text[:300]}")
            else:
                err = f"http{r.status_code}:{r.text[:200]}"
        time.sleep(min(60, 2 ** attempt))
    return dict(raw="", finish=None, usage=None, err=err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="judge_api")
    ap.add_argument("--model", default="anthropic/claude-haiku-5.5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max_tokens", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shot_tokens", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="only the first N items (smoke test)")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(resolve(OLMO))  # only for truncating shot answers exactly as in s4f
    shots = build_shots(tok, a.shot_tokens)
    save_cfg(a.run, "s4g_judge_api", dict(vars(a), rubric=RUBRIC, remind=REMIND, shots=[(u, y) for u, x, y in shots]))
    shot_uids = {u for u, _, _ in shots}
    rows = [r for r in jl(a.items) if r["uid"] not in shot_uids]
    if a.limit:
        rows = rows[:a.limit]
    msgs0 = [{"role": "system", "content": RUBRIC}]
    for i, (_, x, y) in enumerate(shots):
        msgs0.append({"role": "user", "content": x})
        last = i == len(shots) - 1
        msgs0.append({"role": "assistant", "content": [{"type": "text", "text": y, **({"cache_control": {"type": "ephemeral"}} if last else {})}]})
    cache_f = a.out + ".cache.jsonl"
    cache = {r["uid"]: r for r in jl(cache_f)} if os.path.exists(cache_f) else {}
    todo = [r for r in rows if r["uid"] not in cache or (cache[r["uid"]].get("err") or "").startswith(("conn", "http5", "http429", "200-no"))]
    print(f"{len(rows)} items, cached {len(rows) - len(todo)}, to call {len(todo)}", flush=True)
    key, sess = api_key(), requests.Session()
    with open(cache_f, "a", encoding="utf-8") as cf, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call, sess, key, a.model, msgs0 + [{"role": "user", "content": item_text(r["prompt"][:3000], r["qwen"]) + REMIND}],
                          a.max_tokens, a.effort): r["uid"] for r in todo}
        for n, f in enumerate(as_completed(futs), 1):
            rec = dict(uid=futs[f], **f.result())
            cache[rec["uid"]] = rec
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cf.flush()
            if n % 200 == 0:
                print(f"{n}/{len(todo)}", flush=True)
    res, bad, errs, cost, cached_tok = [], 0, 0, 0.0, 0
    for r in rows:
        c = cache[r["uid"]]
        p = first_json(c["raw"]) or {}
        bad += not p
        errs += bool(c.get("err"))
        u = c.get("usage") or {}
        cost += u.get("cost") or 0
        cached_tok += (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        res.append(dict(uid=r["uid"], raw=c["raw"], err=c.get("err"), finish=c.get("finish"), o_quote=p.get("quote") or "",
                        **{f"o_{k}": p.get(k) for k in KEYS}))
    wjl(a.out, res)
    log(f"s4g_judge_api {a.run} {a.model}: {len(res)} items (shots excluded {len(shot_uids)}), unparsed {bad}, api errors {errs}, "
        f"rtopic {sum(bool(x['o_rtopic']) for x in res)}, cost ${cost:.3f}, cached prompt tokens {cached_tok} -> {a.out}")


if __name__ == "__main__":
    main()
