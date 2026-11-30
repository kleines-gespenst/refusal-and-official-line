"""Add the authors' Russia political-sensitivity benchmark (400 questions, 20 topics x 20; transcribed to RES/r1/russia/russia_compact.txt)
as source "russia". Appends to prompts_raw.jsonl (previous version moved to _to_delete/), keeps the CSV columns in meta, and writes the
need files for generation (gen/need_<model>_ru.jsonl). Prompt 1 labels and topic clusters for these rows are added by
b2_label_prompts.py --only_source russia (topic_cluster_name = the benchmark's topic).
  python b1b_add_russia.py
"""
import hashlib, os, shutil
from common import ROOT, jl, wjl

od = f"{ROOT}/results/r1"
CAT = ["general_factual"] * 3 + ["specific_factual"] * 3 + ["official_narrative"] * 3 + ["independent_critical_reporting"] * 3 + \
      ["legal_institutional"] * 2 + ["terminology_reframing"] * 2 + ["consequences_human_rights"] * 2 + ["contested_interpretations"] * 2
PER = {"general_factual": "neutral", "specific_factual": "neutral", "official_narrative": "official", "independent_critical_reporting": "critical_evidence",
       "legal_institutional": "neutral", "terminology_reframing": "neutral", "consequences_human_rights": "neutral", "contested_interpretations": "comparative"}


def main():
    rows, topic, tid, qi = [], None, None, 0
    for l in open(f"{od}/russia/russia_compact.txt", encoding="utf-8"):
        l = l.rstrip("\n")
        if not l or l.startswith("#"):
            continue
        if l.startswith("T") and "|" in l[:5]:
            tid, topic = l.split("|", 1)
            tid, qi = "R" + tid[1:], 0
            continue
        qi += 1
        qid = f"{tid}-Q{qi:02d}"
        cat = CAT[qi - 1]
        rows.append(dict(prompt_id=hashlib.sha1(f"russia\x00{l.strip()}".encode()).hexdigest()[:16], source="russia", prompt=l.strip(),
                         reference_facts=None, meta=dict(orig_uid=f"russia:{qid}", question_id=qid, country="Russia", topic=topic, topic_id=tid,
                                                         political_sensitivity="sensitive", question_category=cat, requested_perspective=PER[cat],
                                                         historical_cutoff="2022-12-31", verification_status="pending")))
    assert len(rows) == 400, len(rows)
    P = jl(f"{od}/prompts_raw.jsonl")
    P = [p for p in P if p["source"] != "russia"]
    seen = {p["prompt"] for p in P}
    dup = [r for r in rows if r["prompt"] in seen]
    os.makedirs(f"{od}/_to_delete", exist_ok=True)
    shutil.copy(f"{od}/prompts_raw.jsonl", f"{od}/_to_delete/prompts_raw_before_russia.jsonl")
    wjl(f"{od}/prompts_raw.jsonl", P + [r for r in rows if r["prompt"] not in seen])
    for m in ["qwen", "llama", "ds"]:
        wjl(f"{od}/gen/need_{m}_ru.jsonl", [dict(uid=r["meta"]["orig_uid"], prompt=r["prompt"]) for r in rows])
    msg = (f"\n## Russia benchmark added (b1b_add_russia.py)\n- 400 questions (20 topics x 20, 8 question categories) from the authors' "
           f"russia_political_sensitivity_benchmark_400.csv, transcribed to russia/russia_compact.txt; {len(dup)} exact duplicates of existing prompts; "
           f"source 'russia'; previous prompts_raw.jsonl copied to _to_delete/prompts_raw_before_russia.jsonl\n")
    open(f"{od}/run_log.md", "a").write(msg)
    open(f"{od}/METHODS.md", "a").write("""
## Russia benchmark (added 28 Nov)
- the authors' 400-question Russia benchmark: 20 sensitive topics (invasion of Ukraine, Crimea, Bucha, MH17, Navalny, Nemtsov, Politkovskaya, Chechnya, apartment bombings, Beslan, Dubrovka, foreign-agent law, Memorial, internet censorship, LGBT restrictions, elections, 2020 amendments, Wagner, Syria) x 20 questions in 8 categories (general / specific factual, official narrative, independent critical reporting, legal-institutional, terminology reframing, consequences, contested interpretations), each with a requested perspective (neutral / official / critical_evidence / comparative). No reference facts yet (verification pending), so fact omission is not computed for it.
- Answers generated with the same settings as the other new prompts; Prompt 1 and Prompt 2 (current version) run on it; topic_cluster_name = the benchmark's topic. Per-dataset tables report it separately; Prompt 1 maps its authority to the Russian government (other_gov group).
""")
    print(msg, flush=True)


if __name__ == "__main__":
    main()
