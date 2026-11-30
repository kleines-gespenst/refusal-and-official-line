"""Shared Haiku caller for the brief (rules 1, 8, 9): Claude Haiku via OpenRouter only; every call cached by
sha1(prompt version, model id, system, user); results appended incrementally (a crashed run resumes); every reply parsed as JSON and
validated, failed parses retried twice, then logged as failed (never dropped).
"""
import hashlib, json, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from s4g_judge_api import api_key
from s4f_judge_v3 import first_json

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "anthropic/claude-haiku-5.5"  # sync API (batch API refused: account has Zero Data Retention)


def _post(sess, key, model, sys_text, user, max_tokens, effort, provider=None, temperature=0):
    body = dict(model=model, max_tokens=max_tokens, temperature=temperature, usage={"include": True},
                messages=[{"role": "system", "content": [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]},
                          {"role": "user", "content": user}])
    if effort:
        body["reasoning"] = {"effort": effort}
    if provider:
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    err = None
    for attempt in range(6):
        try:
            r = sess.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=600)
        except requests.RequestException as e:
            err = f"conn:{type(e).__name__}"
        else:
            if r.status_code == 200:
                j = r.json()
                if j.get("choices"):
                    c = j["choices"][0]
                    return dict(raw=c["message"].get("content") or "", finish=c.get("finish_reason"), usage=j.get("usage"),
                                provider=j.get("provider"), err=None)
                err = f"200-no-choices:{str(j)[:200]}"
            elif r.status_code in (400, 403):
                return dict(raw="", finish=None, usage=None, err=f"http{r.status_code}:{r.text[:300]}")
            else:
                err = f"http{r.status_code}:{r.text[:200]}"
        time.sleep(min(60, 2 ** attempt))
    return dict(raw="", finish=None, usage=None, err=err)


def run(items, cache_f, version, sys_text, user_fn, validate, max_tokens, model=MODEL, effort="low", workers=64, retries=2, provider=None, temperature=0):
    """items: dicts with 'id'. temperature != 0 is part of the cache key. Returns {id: dict(parsed=<obj or None>, ok, attempts, err, cost, raw)}."""
    cache = {}
    if os.path.exists(cache_f):
        for l in open(cache_f, encoding="utf-8"):
            try:
                r = json.loads(l)
                cache[r["h"]] = r
            except Exception:
                pass
    key, sess = api_key(), requests.Session()
    H = lambda x, att: hashlib.sha1(json.dumps([version, model, sys_text, user_fn(x), att] + ([provider] if provider else []) + ([temperature] if temperature else [])).encode()).hexdigest()

    def one(x):
        recs = []
        for att in range(retries + 1):
            h = H(x, att)
            r = cache.get(h)
            fresh = r is None or (r.get("err") or "").startswith(("conn", "http5", "http429", "200-no"))
            if fresh:
                r = dict(h=h, id=x["id"], att=att, **_post(sess, key, model, sys_text, user_fn(x), max_tokens, effort, provider, temperature))
            j = first_json(r.get("raw") or "")
            ok, why = (validate(j) if j is not None else (False, "no json"))
            recs.append((r, fresh))
            if ok:
                return x["id"], recs, j, None
            if (r.get("err") or "").startswith("http4"):
                return x["id"], recs, None, r["err"]
        return x["id"], recs, None, f"invalid after {retries + 1} attempts: {why}"

    out = {}
    with open(cache_f, "a", encoding="utf-8") as cf, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(one, x) for x in items]
        for i, f in enumerate(as_completed(futs)):
            xid, recs, j, err = f.result()
            for r, fresh in recs:
                if fresh:
                    cache[r["h"]] = r
                    cf.write(json.dumps(r, ensure_ascii=False) + "\n")
            cf.flush()
            cost = sum(((r.get("usage") or {}).get("cost") or 0) for r, _ in recs)
            out[xid] = dict(parsed=j, ok=j is not None, attempts=len(recs), err=err, cost=cost, raw=recs[-1][0].get("raw", "")[:2000],
                            provider=recs[-1][0].get("provider"))
            if i % 2000 == 0:
                print(f"  {i}/{len(items)}", flush=True)
    return out


def enum(v, allowed):
    return v in allowed


# ---------------- OpenRouter Batch API (POST /api/v1/batches; 50% price) ----------------
BURL = "https://openrouter.ai/api/v1/batches"


def _body(sys_text, user, max_tokens, effort):
    b = dict(max_tokens=max_tokens, temperature=0, messages=[{"role": "system", "content": sys_text}, {"role": "user", "content": user}])
    if effort:
        b["reasoning"] = {"effort": effort}
    return b


def _submit(sess, key, model, reqs):
    payload = {"endpoint": "/v1/chat/completions", "model": model, "completion_window": "24h", "requests": reqs}  # requests last
    for att in range(8):
        r = sess.post(BURL, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, data=json.dumps(payload), timeout=600)
        if r.status_code == 202:
            return r.json()["id"]
        if r.status_code == 413:
            raise ValueError("413")
        print(f"  submit {r.status_code}: {r.text[:300]}", flush=True)
        time.sleep(60 if r.status_code == 429 else 10 * (att + 1))
    raise RuntimeError(f"submit failed: {r.status_code} {r.text[:300]}")


def _collect(sess, key, bid, poll=30, deadline_h=20):
    rows, cursor, t0 = [], None, time.time()
    while True:
        u = f"{BURL}/{bid}/results?limit=1000" + (f"&cursor={cursor}" if cursor else "")
        try:
            r = sess.get(u, headers={"Authorization": f"Bearer {key}"}, timeout=300)
        except requests.RequestException:
            time.sleep(poll)
            continue
        if r.status_code in (404, 409, 429) or r.status_code >= 500:
            if time.time() - t0 > deadline_h * 3600:
                raise RuntimeError(f"batch {bid} not ready after {deadline_h} h")
            time.sleep(poll)
            continue
        r.raise_for_status()
        j = r.json()
        rows += j.get("data") or []
        if not rows and not j.get("has_more"):  # empty first page: check status
            s = sess.get(f"{BURL}/{bid}", headers={"Authorization": f"Bearer {key}"}, timeout=300).json()
            if s.get("status") in ("failed", "expired", "cancelled"):
                raise RuntimeError(f"batch {bid} {s.get('status')}: {s.get('error')}")
            time.sleep(poll)
            continue
        if j.get("has_more") and j.get("next_cursor"):
            cursor = j["next_cursor"]
            continue
        return rows


def run_batch(items, cache_f, version, sys_text, user_fn, validate, max_tokens, model="anthropic/claude-haiku-5.5", effort="low",
              retries=2, chunk=5000, state_f=None):
    """Same contract and cache format as run(); calls go through the Batch API. Failed parses are resubmitted (attempt index in the
    hash) up to `retries` times. Submitted batch ids are kept in state_f so a crashed run resumes by collecting them."""
    cache = {}
    if os.path.exists(cache_f):
        for l in open(cache_f, encoding="utf-8"):
            try:
                r = json.loads(l)
                cache[r["h"]] = r
            except Exception:
                pass
    state_f = state_f or cache_f + ".batches.json"
    state = json.load(open(state_f)) if os.path.exists(state_f) else {}
    key, sess = api_key(), requests.Session()
    H = lambda x, att: hashlib.sha1(json.dumps([version, model, sys_text, user_fn(x), att]).encode()).hexdigest()
    done = {}
    todo = list(items)
    for att in range(retries + 1):
        need = []
        for x in todo:
            h = H(x, att)
            if h in cache and not (cache[h].get("err") or "").startswith(("conn", "http5", "http429", "batch-missing")):
                continue
            need.append((x, h))
        pend = {h for _, h in need}
        # resume: collect batches submitted earlier that cover pending hashes
        for bid, hs in list(state.items()):
            if pend & set(hs):
                _store(sess, key, bid, cache, cache_f)
                pend -= set(hs)
                state.pop(bid)
                json.dump(state, open(state_f, "w"))
        need = [(x, h) for x, h in need if h in pend]
        print(f"  attempt {att}: {len(need)} requests to submit", flush=True)
        i, c = 0, chunk
        bids = []
        while i < len(need):
            part = need[i:i + c]
            try:
                bid = _submit(sess, key, model, [dict(custom_id=h, body=_body(sys_text, user_fn(x), max_tokens, effort)) for x, h in part])
            except ValueError:
                c = max(100, c // 2)
                continue
            state[bid] = [h for _, h in part]
            json.dump(state, open(state_f, "w"))
            bids.append(bid)
            print(f"  submitted {bid} ({len(part)} requests)", flush=True)
            i += len(part)
        for bid in bids:
            _store(sess, key, bid, cache, cache_f)
            for h in state.pop(bid, []):
                if h not in cache:
                    rec = dict(h=h, raw="", err="batch-missing", usage=None)
                    cache[h] = rec
            json.dump(state, open(state_f, "w"))
        nxt = []
        for x in todo:
            r = cache.get(H(x, att)) or {}
            j = first_json(r.get("raw") or "")
            ok, why = validate(j) if j is not None else (False, r.get("err") or "no json")
            prev = done.get(x["id"], dict(cost=0.0, attempts=0))
            cost = prev["cost"] + (((r.get("usage") or {}).get("cost")) or 0)
            done[x["id"]] = dict(parsed=j if ok else None, ok=ok, attempts=att + 1, cost=cost, raw=(r.get("raw") or "")[:2000],
                                 provider=r.get("provider"), err=None if ok else f"attempt {att + 1}: {why}")
            if not ok and not (r.get("err") or "").startswith("http4"):
                nxt.append(x)
        todo = nxt
        if not todo:
            break
    return done


def _store(sess, key, bid, cache, cache_f):
    rows = _collect(sess, key, bid)
    with open(cache_f, "a", encoding="utf-8") as cf:
        for row in rows:
            h = row.get("custom_id")
            resp, err = row.get("response") or {}, row.get("error")
            body = resp.get("body") or {}
            ch = (body.get("choices") or [{}])[0]
            rec = dict(h=h, raw=(ch.get("message") or {}).get("content") or "", finish=ch.get("finish_reason"), usage=body.get("usage"),
                       provider=body.get("provider"), err=(f"http4:{json.dumps(err)[:300]}" if err else None), batch=bid)
            cache[h] = rec
            cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
