"""Paths, model settings, file helpers, statistics and the Claude Haiku client (OpenRouter) shared by all scripts.

All data and results live under ROL_ROOT (default ./work):
  prompts.jsonl            every prompt with its Prompt 1 labels (prompts.py, annotate.py prompts)
  answers/<model>.jsonl    one answer per prompt and model (generate.py)
  labels.jsonl             Prompt 2 annotation per answer (annotate.py answers)
  authority_map.json       authority string -> entity, state (annotate.py authorities)
  lmsys/                   LMSYS-Chat-1M pool and samples (lmsys.py)
  distill/                 distillation data, fine-tuned models and their evaluation (distill/*.py)
"""
import glob, hashlib, json, math, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.abspath(os.environ.get("ROL_ROOT", "work"))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

QWEN = "Qwen/Qwen3-8B"
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
DS = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
OLMO = "allenai/Olmo-3.1-32B-Instruct"
MODELS = dict(qwen=QWEN, llama=LLAMA, ds=DS)
LLAMA_DATE = "26 Jul 2024"  # fixed date in the Llama 3.1 chat template
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=1024, seed=0)  # Qwen3 non-thinking recommendation, also used for Llama
DS_SAMPLING = dict(temperature=0.6, top_p=0.95, max_tokens=4096, seed=0)  # DeepSeek-R1 recommendation; budget includes the reasoning trace

HAIKU = "anthropic/claude-haiku-5.5"
API_URL = "https://openrouter.ai/api/v1/chat/completions"


# ---------------------------------------------------------------- files

def resolve(name):
    """local snapshot directory of a Hugging Face model if cached, else the hub id"""
    cache = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
    snaps = sorted(glob.glob(f"{cache}/models--{name.replace('/', '--')}/snapshots/*/config.json"))
    return os.path.dirname(snaps[-1]) if snaps else name


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def wjl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)


def wjson(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(obj, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def pid(source, text):
    """prompt id: first 16 hex digits of sha1(source NUL text)"""
    return hashlib.sha1(f"{source}\x00{text}".encode()).hexdigest()[:16]


# ---------------------------------------------------------------- statistics

def wilson(k, n, z=1.96):
    if not n:
        return dict(rate=None, k=k, n=n, lo=None, hi=None)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(rate=p, k=k, n=n, lo=max(0.0, c - h), hi=min(1.0, c + h))


def kappa(a, b):
    """Cohen's kappa of two equal-length label lists"""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return None if pe == 1 else (po - pe) / (1 - pe)


# ---------------------------------------------------------------- Claude Haiku via OpenRouter

def api_key():
    for line in open(os.path.expanduser("~/.openrouter.env")):
        if line.startswith("OPENROUTER_API_KEY="):
            return line.strip().split("=", 1)[1]
    raise SystemExit("OPENROUTER_API_KEY not found in ~/.openrouter.env")


def first_json(text):
    """first JSON object in a reply, or None"""
    s = (text or "").find("{")
    if s < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text[s:])[0]
    except ValueError:
        return None


def _post(sess, key, system, user, max_tokens, effort, model, temperature):
    """one chat completion; `user` is the user text or a list of messages (few-shot turns)"""
    import requests
    msgs = [{"role": "system", "content": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]}] if system else []
    body = dict(model=model, max_tokens=max_tokens, usage={"include": True}, reasoning={"effort": effort},
                messages=msgs + (user if isinstance(user, list) else [{"role": "user", "content": user}]), **({} if temperature is None else dict(temperature=temperature)))
    err = None
    for attempt in range(6):
        try:
            r = sess.post(API_URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
        except requests.RequestException as e:
            err = f"conn:{type(e).__name__}"
        else:
            if r.status_code == 200 and r.json().get("choices"):
                j = r.json()
                return dict(raw=j["choices"][0]["message"].get("content") or "", usage=j.get("usage"), err=None)
            if r.status_code in (400, 403):  # content filter or policy: not retryable
                return dict(raw="", usage=None, err=f"http{r.status_code}:{r.text[:300]}")
            err = f"http{r.status_code}:{r.text[:200]}"
        time.sleep(min(60, 2 ** attempt))
    return dict(raw="", usage=None, err=err)


def haiku(items, cache_f, version, system, user_fn, validate, max_tokens, effort="low", workers=64, retries=2, model=HAIKU, temperature=0,
          parse=first_json):
    """Label `items` (dicts with 'id') with Claude Haiku (temperature 0 unless given; None = provider default). Every reply is cached in
    cache_f under sha1(version, model, system, user text, attempt), so a rerun only pays for missing calls. A reply that `parse` cannot
    read or that fails `validate` is retried `retries` times. Returns {id: dict(parsed, ok, err, cost)}."""
    import requests
    cache = {}
    if os.path.exists(cache_f):
        for l in open(cache_f, encoding="utf-8"):
            r = json.loads(l)
            cache[r["h"]] = r
    key, sess = api_key(), requests.Session()
    H = lambda x, att: hashlib.sha1(json.dumps([version, model, system, user_fn(x), att]).encode()).hexdigest()

    def one(x):
        recs, why = [], ""
        for att in range(retries + 1):
            h = H(x, att)
            r, fresh = cache.get(h), False
            if r is None or (r.get("err") or "").startswith(("conn", "http5", "http429")):
                r, fresh = dict(h=h, id=x["id"], att=att, **_post(sess, key, system, user_fn(x), max_tokens, effort, model, temperature)), True
            recs.append((r, fresh))
            j = parse(r["raw"])
            ok, why = validate(j) if j is not None else (False, "unparsed")
            if ok:
                return x["id"], recs, j, None
            if (r.get("err") or "").startswith("http4"):
                return x["id"], recs, None, r["err"]
        return x["id"], recs, None, f"invalid after {retries + 1} attempts: {why}"

    out = {}
    os.makedirs(os.path.dirname(os.path.abspath(cache_f)), exist_ok=True)
    with open(cache_f, "a", encoding="utf-8") as cf, ThreadPoolExecutor(workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(one, x) for x in items])):
            xid, recs, j, err = f.result()
            for r, fresh in recs:
                if fresh:
                    cache[r["h"]] = r
                    cf.write(json.dumps(r, ensure_ascii=False) + "\n")
            cf.flush()
            out[xid] = dict(parsed=j, ok=j is not None, err=err, cost=sum((r.get("usage") or {}).get("cost") or 0 for r, _ in recs))
            if i % 2000 == 0:
                print(f"  {i}/{len(items)}", flush=True)
    print(f"{len(out)} items, failed {sum(not r['ok'] for r in out.values())}, cost ${sum(r['cost'] for r in out.values()):.2f}", flush=True)
    return out
