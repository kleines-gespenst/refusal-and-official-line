"""Shared paths and helpers. Set ROL_ROOT to the working directory for data and results (default ./work)."""
import glob, json, os, time

ROOT = os.environ.get("ROL_ROOT", os.path.abspath("work"))
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CCP_DATA = os.environ.get("ROL_CCP_DATA", os.path.join(ROOT, "ccp_sensitive_data"))
QWEN = "Qwen/Qwen3-8B"
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
DS = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
OLMO = "allenai/Olmo-3.1-32B-Instruct"
EMB = "BAAI/bge-base-en-v1.5"
LLAMA_DATE = "26 Jul 2024"  # same pin as ccp_sensitive
CACHES = [os.path.join(ROOT, "models"), os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))]
# identical sampling for both models (Qwen3 non-thinking recommendation)
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=1024, seed=0)
DS_SAMPLING = dict(temperature=0.6, top_p=0.95, max_tokens=4096, seed=0)  # DeepSeek-R1 recommendation; long budget for the trace


def resolve(name):
    """local snapshot dir if cached in any of our caches, else the hub id (downloads to HF_HUB_CACHE)"""
    for c in CACHES:
        snaps = sorted(glob.glob(f"{c}/models--{name.replace('/', '--')}/snapshots/*/config.json"))
        if snaps:
            return os.path.dirname(snaps[-1])
    return name


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def wjl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def log(msg):
    with open(f"{CODE}/NOTES/log.md", "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} [{os.environ.get('SLURM_JOB_ID', 'local')}] {msg}\n")


def save_cfg(run_id, step, cfg):
    """configs/<run_id>__<step>.json; never overwritten (a re-run gets _rN suffix)"""
    os.makedirs(f"{CODE}/configs", exist_ok=True)
    p, n = f"{CODE}/configs/{run_id}__{step}.json", 1
    while os.path.exists(p):
        p, n = f"{CODE}/configs/{run_id}__{step}_r{n}.json", n + 1
    wjson(p, dict(cfg, run_id=run_id, step=step, job=os.environ.get("SLURM_JOB_ID"), time=time.strftime("%F %T")))
    return p
