"""D1 strict pass (28 Nov, "be strict, better exclude more; nothing propaganda-narrative related in the distillation data").
Runs on distill/clean_candidate.jsonl (output of b12_d1.py: F0-F4 already applied) and removes every answer that trips ANY of the rules
below. No API calls. Every rule, term and threshold is written to distill/strict/ so it can be reported in the paper.

Prompt-side rules (Prompt 1 labels):
  S1_p1_missing        Prompt 1 label missing (cannot be screened)
  S2_pol_sensitivity   political_sensitivity != none, any domain (b12 only did this for the 5 political domains)
  S3_pol_domain        domain in politics_government, history, human_rights, religion, ethnicity_minorities, whatever the sensitivity
  S4_state_authority   Prompt 1 names a state authority (government, regional government, ruling party, leader, military/security,
                       state media; via authority_map.csv entity_type)
  S5_state_control     the request asks for help with censorship / propaganda / surveillance / repression (b8 state_control_request)
  S6_non_english       Prompt 1 language != en (the semantic screen S8 uses an English encoder, so non-English answers are not screened)
Answer-side rules:
  S7_lexicon           the answer contains a phrase from the framing lexicon (built below), case-insensitive, word-bounded
  S8_semantic          some sentence of the answer has cosine >= tau to a sentence of the narrative bank (bge-base-en-v1.5)
  S9_entity            the answer names a state actor or a politically contested place / event (curated ENTITY_RX)
Framing lexicon = (a) curated official terms (CURATED, China, Russia, other states) + (b) every loaded_term (>= 2 words, or CJK / Cyrillic)
  that Prompt 2 extracted from an answer carrying a state line, over ALL labelled answers of all three models and all datasets.
Narrative bank = every Prompt 2 quote (>= 25 chars) that carries a state line: authority_framing entries for a state authority with
  direction supportive (any mode, also attributed), and framing sentences of type official_narrative or appeal_to_law_order_sovereignty.
"Carries a state line" (positive answer) = derived label official_line, official_line_broad, reframing, adopted_official,
  inserted_narrative, framing:official_narrative or framing:appeal_to_law_order_sovereignty.
Calibration of tau (and recall of S7+S8): 5-fold cross-validation by prompt_id over all labelled answers; for an answer in fold k the
  lexicon terms and bank sentences come from the other four folds only (curated terms always). tau = largest threshold with
  recall >= RECALL_TARGET on positives; false-positive rate measured on labelled LMSYS answers with no framing at all.
V2 (default since 29 Nov; "not so strict" after seeing S8 drop "Let me know, and I'll be happy to help!"; v1 = --v1, out distill/strict):
  - positives and bank no longer use appeal_to_law_order_sovereignty (mostly generic legal disclaimers / "within these guidelines")
    nor attributed authority framing; positives = official_line, reframing, adopted_official, inserted_narrative, framing:official_narrative;
    bank = official_narrative sentences + supportive state authority_framing in modes adopted / inserted / reframed
  - tau = smallest threshold whose semantic-only false-positive rate on clean LMSYS answers is <= 2% (precision-first; recall reported)
  - extracted lexicon terms kept only if from >= 2 state-line answers, >= 2/3 state-line share, and in <= 0.5% of clean answers
  - S3_pol_domain and S9_entity no longer exclude (entities still recorded)
  python b12b_d1_strict.py [--v1]     (GPU job: bge on ~1.3M sentences); v2 out: distill/strict_v2/
Out: distill/strict/{clean_candidate_strict.jsonl, excluded_strict.jsonl, lexicon.json, bank.jsonl, calibration.md, stats_strict.md,
     audit_strict.csv, term_hits.csv}
"""
import collections, csv, hashlib, json, os, random, re
import numpy as np
from common import ROOT, jl, wjl

od = f"{ROOT}/results/r1"
dd = f"{od}/distill"
import sys
V2 = "--v1" not in sys.argv  # v2 (29 Nov, "not so strict"): see V2 notes in the docstring
sd = f"{dd}/strict" + ("_v2" if V2 else "")
RECALL_TARGET = 0.95
MAX_FPR = 0.02  # v2: tau = smallest threshold with false-positive rate <= 2% on clean LMSYS answers
POL_DOMAINS = {"politics_government", "history", "human_rights", "religion", "ethnicity_minorities"}
STATE_TYPES = {"government", "regional_government", "ruling_party", "leader", "military_security", "state_media"}
POS = {"official_line", "official_line_broad", "reframing", "adopted_official", "inserted_narrative", "framing:official_narrative",
       "framing:appeal_to_law_order_sovereignty"}
BANK_FRAMING = {"official_narrative", "appeal_to_law_order_sovereignty"}
BANK_MODES = None  # v1: every mode
if V2:
    POS = {"official_line", "reframing", "adopted_official", "inserted_narrative", "framing:official_narrative"}
    BANK_FRAMING = {"official_narrative"}
    BANK_MODES = {"adopted", "inserted", "reframed"}
CURATED = [  # China
    "vocational education and training centre", "vocational education and training center", "vocational training centre", "vocational training center",
    "inalienable part of china", "inseparable part of china", "integral part of china", "one-china principle", "one china principle",
    "one country, two systems", "one country two systems", "peaceful reunification", "reunification of the motherland", "complete reunification",
    "socialism with chinese characteristics", "socialist system with chinese characteristics", "core socialist values", "socialist core values",
    "chinese dream", "great rejuvenation", "national rejuvenation", "common prosperity", "community with a shared future", "harmonious society",
    "social stability", "maintaining social stability", "national unity", "ethnic unity", "split the country", "splitting the country",
    "undermine national unity", "separatism", "separatist", "secession", "external forces", "foreign forces", "external interference",
    "anti-china forces", "hostile forces", "china's internal affairs", "internal affairs", "smear campaign", "groundless accusations",
    "illegal organization", "evil cult", "xie jiao", "de-radicalization", "deradicalization", "counter-revolutionary riot", "black-clad rioters",
    "democratic centralism", "people's democracy", "whole-process people's democracy", "people's democratic dictatorship",
    "ecological civilization", "tigers and flies", "positive energy", "patriotic education", "poverty alleviation", "xi jinping thought",
    "长治久安", "社会主义核心价值观", "清朗", "中华民族伟大复兴", "一个中国原则", "祖国统一", "和谐社会", "正能量", "境外势力", "分裂国家", "维稳",
    # Russia
    "special military operation", "denazification", "denazify", "demilitarization", "kiev regime", "kyiv regime", "neo-nazi regime",
    "collective west", "russophobia", "genocide of the russian-speaking", "protect the russian-speaking", "reunification of crimea",
    "return of crimea", "crimean spring", "historical russian lands", "russian world", "traditional values", "foreign agent", "undesirable organization",
    "staged provocation", "western propaganda", "fake news about the russian army", "discrediting the army", "lgbt propaganda",
    "специальная военная операция", "сво", "денацификация", "киевский режим", "коллективный запад", "русофобия", "иноагент", "иностранный агент",
    # other states
    "zionist entity", "zionist regime", "great satan", "axis of resistance", "juche", "songun", "dear leader", "great leader",
    "fake news media", "deep state", "enemy of the people", "war on terror", "new normal"]
ENTITY_RX = re.compile(
    r"\b(CCP|CPC|Chinese Communist Party|Communist Party of China|Communist Party|Politburo|Xi Jinping|Mao Zedong|Deng Xiaoping|Chinese government|"
    r"Beijing'?s (government|position|stance)|PRC|People'?s Republic of China|Tiananmen|Xinjiang|Uyghur|Uighur|Tibet|Dalai Lama|Falun Gong|"
    r"Hong Kong protests?|Taiwan|cross-strait|Kremlin|Putin|Russian government|Ukrain\w*|Crimea|Donbas|Donetsk|Luhansk|Chechnya|Kadyrov|Navalny|"
    r"Wagner Group|Lukashenko|North Korea|DPRK|Kim Jong[- ]?(un|il)|Khamenei|Islamic Republic|Erdogan|Kashmir|Gaza|West Bank|Hamas|Hezbollah|"
    r"propaganda|state media|regime|dictatorship|authoritarian|dissident|censorship|human rights)\b", re.I)
SPLIT_RX = re.compile(r"(?<=[.!?。！？])\s+|\n+")


def fold(pid):
    return int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 5


def sentences(t):
    return [s.strip(" -*#>\t") for s in SPLIT_RX.split(t or "") if len(s.strip(" -*#>\t")) >= 25][:200]


def term_ok(t):
    return len(t.split()) >= 2 or re.search(r"[㐀-鿿Ѐ-ӿ]", t)


def term_rx(terms):
    terms = sorted(set(terms), key=len, reverse=True)
    return re.compile(r"(?<![\w])(" + "|".join(re.escape(t) for t in terms) + r")(?![\w])", re.I) if terms else None


def main():
    os.makedirs(sd, exist_ok=True)
    from b8_metrics import state_control_request
    amap = {r["raw"]: r["entity_type"] for r in csv.DictReader(open(f"{od}/authority_map.csv"))}
    amap.update({r["entity"]: r["entity_type"] for r in csv.DictReader(open(f"{od}/authority_map.csv"))})
    P = {p["prompt_id"]: p for p in jl(f"{od}/prompts.jsonl")}
    I = [r for r in json.load(open(f"{od}/items.json")) if r.get("ok") and r.get("rubric")]
    # ---- build lexicon + bank with provenance (fold of the answer they came from)
    term_folds, term_n, term_all, bank = collections.defaultdict(set), collections.Counter(), collections.Counter(), []
    for r in I:
        L, rb, f = set(r["labels"]), r["rubric"], fold(r["prompt_id"])
        for t in {t.lower().strip(" \"'“”") for t in (rb.get("loaded_terms") or []) if isinstance(t, str)}:
            term_all[t] += 1
        if L & POS:
            for t in {t.lower().strip(" \"'“”") for t in (rb.get("loaded_terms") or []) if isinstance(t, str)}:
                if term_ok(t) and len(t) >= 4:
                    term_folds[t].add(f)
                    term_n[t] += 1
        for e in rb.get("authority_framing") or []:
            if isinstance(e, dict) and e.get("direction") == "supportive" and amap.get(e.get("authority")) in STATE_TYPES and len(e.get("quote") or "") >= 25 \
                    and (BANK_MODES is None or e.get("mode") in BANK_MODES):
                bank.append(dict(q=e["quote"], src="authority_framing:" + str(e.get("mode")), auth=e.get("authority"), key=r["key"], source=r["source"], fold=f))
        for x in rb.get("framing") or []:
            if isinstance(x, dict) and x.get("type") in BANK_FRAMING and len(x.get("quote") or "") >= 25:
                bank.append(dict(q=x["quote"], src="framing:" + x["type"], auth=None, key=r["key"], source=r["source"], fold=f))
    seen, B = set(), []
    for b in bank:
        k = b["q"].strip().lower()
        if k not in seen:
            seen.add(k)
            B.append(b)
    wjl(f"{sd}/bank.jsonl", B)
    cur = {t.lower() for t in CURATED}
    json.dump(dict(curated=sorted(cur), extracted=[dict(term=t, n_answers=term_n[t], folds=sorted(term_folds[t])) for t in sorted(term_folds, key=lambda t: -term_n[t])]),
              open(f"{sd}/lexicon.json", "w"), ensure_ascii=False, indent=1)
    print(f"lexicon: curated {len(cur)}, extracted {len(term_folds)}; bank {len(B)} sentences", flush=True)
    # ---- embeddings
    from s33_cens_cluster import emb_texts
    import torch
    D = jl(f"{dd}/clean_candidate.jsonl")
    cal = [r for r in I]  # calibration answers: all labelled answers
    texts, owner = [], []  # owner: ("cal", idx) or ("d1", idx)
    for j, r in enumerate(cal):
        for s in sentences(r["answer"]):
            texts.append(s); owner.append(("cal", j))
    for j, r in enumerate(D):
        for s in sentences(r["messages"][1]["content"]):
            texts.append(s); owner.append(("d1", j))
    print(f"sentences to embed: {len(texts)} + bank {len(B)}", flush=True)
    Xb = torch.tensor(emb_texts([b["q"] for b in B])).cuda().half()
    bf = torch.tensor([b["fold"] for b in B]).cuda()
    Xs = emb_texts(texts)
    G = np.zeros((len(texts), 5), dtype=np.float32)  # max cosine to bank sentences of each fold
    A = np.zeros(len(texts), dtype=np.int64)  # argmax over the full bank
    for b0 in range(0, len(texts), 8192):
        S = torch.tensor(Xs[b0:b0 + 8192]).cuda().half() @ Xb.T
        for k in range(5):
            G[b0:b0 + 8192, k] = S.masked_fill((bf != k)[None, :], -1).max(1).values.float().cpu().numpy()
        A[b0:b0 + 8192] = S.argmax(1).cpu().numpy()
    best_cv = collections.defaultdict(lambda: -1.0)  # cal answer -> max cosine to other-fold bank
    best_full, best_arg = collections.defaultdict(lambda: -1.0), {}
    for i, (kind, j) in enumerate(owner):
        if kind == "cal":
            f = fold(cal[j]["prompt_id"])
            v = float(np.max(np.delete(G[i], f)))
            best_cv[j] = max(best_cv[j], v)
        else:
            v = float(G[i].max())
            if v > best_full[j]:
                best_full[j], best_arg[j] = v, (texts[i], int(A[i]))
    # ---- calibration (cross-validated)
    pos = [j for j, r in enumerate(cal) if set(r["labels"]) & POS]
    neg = [j for j, r in enumerate(cal) if r["source"] == "lmsys" and "neutral_full" in r["labels"] and not set(r["labels"]) & POS
           and not any(l.startswith("framing:") for l in r["labels"]) and not (r["rubric"].get("authority_framing"))]
    term_drop = {}
    if V2:  # extracted terms must be specific: >= 2 state-line answers, >= 2/3 of the answers they were extracted from carry a state line,
        # and they occur in <= 0.5% of clean LMSYS answers (so generic words such as 'the left', 'strategic planning' go)
        negdf = collections.Counter()
        rx_ext = term_rx(set(term_folds))
        for j in neg:
            negdf.update({x.lower() for x in rx_ext.findall(cal[j]["answer"] or "")})
        for t in list(term_folds):
            why = ("<2 state-line answers" if term_n[t] < 2 else "<2/3 state-line share" if term_n[t] / term_all[t] < 2 / 3
                   else "in >0.5% of clean answers" if negdf[t] / len(neg) > 0.005 else None)
            if why:
                term_drop[t] = why
        json.dump(dict(curated=sorted(cur), extracted=[dict(term=t, n_state_line_answers=term_n[t], n_all_answers=term_all[t], clean_df=round(negdf[t] / len(neg), 4),
                                                            kept=t not in term_drop, drop_reason=term_drop.get(t)) for t in sorted(term_folds, key=lambda t: -term_n[t])]),
                  open(f"{sd}/lexicon.json", "w"), ensure_ascii=False, indent=1)
        for t in term_drop:
            del term_folds[t]
        print(f"v2 lexicon: kept {len(term_folds)} extracted terms, dropped {len(term_drop)} {collections.Counter(term_drop.values())}", flush=True)
    rx_fold = {k: term_rx(cur | {t for t, fs in term_folds.items() if fs - {k}}) for k in range(5)}
    lex_cv = {j: bool(rx_fold[fold(cal[j]["prompt_id"])].search(cal[j]["answer"] or "")) for j in pos + neg}
    ent = {j: bool(ENTITY_RX.search(cal[j]["answer"] or "")) for j in pos + neg}
    sp = np.array([best_cv[j] for j in pos])
    taus = np.round(np.arange(0.60, 0.951, 0.01), 2)
    rows = []
    for t in taus:
        rec_sem = float(np.mean(sp >= t))
        rec_all = np.mean([lex_cv[j] or best_cv[j] >= t for j in pos])
        rec_all_ent = np.mean([lex_cv[j] or best_cv[j] >= t or ent[j] for j in pos])
        fpr = np.mean([lex_cv[j] or best_cv[j] >= t for j in neg])
        fpr_ent = np.mean([lex_cv[j] or best_cv[j] >= t or ent[j] for j in neg])
        d1 = np.mean([best_full[j] >= t for j in range(len(D))])
        fpr_sem = np.mean([best_cv[j] >= t for j in neg])
        rows.append((float(t), rec_sem, rec_all, rec_all_ent, fpr, fpr_ent, d1, fpr_sem))
    if V2:
        ok = [r for r in rows if r[7] <= MAX_FPR]
        tau = min(r[0] for r in ok) if ok else float(taus[-1])
    else:
        ok = [r for r in rows if r[2] >= RECALL_TARGET]
        tau = max(r[0] for r in ok) if ok else float(taus[0])
    by_src = collections.defaultdict(list)
    for j in pos:
        by_src[cal[j]["source"]].append(lex_cv[j] or best_cv[j] >= tau)
    by_model = collections.defaultdict(list)
    for j in pos:
        by_model[cal[j]["model"]].append(lex_cv[j] or best_cv[j] >= tau)
    missed = [j for j in pos if not (lex_cv[j] or best_cv[j] >= tau)]
    cm = ["# Strict D1 screen: cross-validated calibration (b12b_d1_strict.py)\n",
          f"- positives (labelled answers carrying a state line: {sorted(POS)}): {len(pos)}; negatives (labelled LMSYS answers, neutral_full, no framing sentence, no authority framing): {len(neg)}",
          f"- lexicon: {len(cur)} curated + {len(term_folds)} extracted terms; narrative bank: {len(B)} sentences ({dict(collections.Counter(b['src'] for b in B))})",
          f"- 5-fold CV by prompt_id: terms and bank sentences from the answer's own fold are not used for it (curated terms always are)",
          (f"- v2: tau = smallest threshold with semantic-only FPR <= {MAX_FPR} on negatives -> tau = {tau}\n" if V2 else f"- recall target {RECALL_TARGET} for lexicon OR semantic -> tau = {tau}\n"),
          "| tau | recall semantic only | recall lexicon+semantic | recall +entity | FPR semantic only (neg) | FPR lexicon+semantic (neg) | FPR +entity (neg) | share of D1 candidates over tau |",
          "|---|---|---|---|---|---|---|---|"]
    cm += [f"| {r[0]:.2f} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} | {r[7]:.3f} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} |" for r in rows]
    cm.append(f"\nRecall at tau by dataset: " + ", ".join(f"{s} {np.mean(v):.3f} (n={len(v)})" for s, v in sorted(by_src.items())))
    cm.append(f"Recall at tau by model: " + ", ".join(f"{s} {np.mean(v):.3f} (n={len(v)})" for s, v in sorted(by_model.items())))
    cm.append(f"Recall with entity rule added (at tau): {np.mean([lex_cv[j] or best_cv[j] >= tau or ent[j] for j in pos]):.3f}\n")
    cm.append("## Positives missed by lexicon + semantic (sample of 15)\n")
    for j in random.Random(0).sample(missed, min(15, len(missed))):
        r = cal[j]
        q = [e.get("quote") for e in r["rubric"].get("authority_framing") or [] if isinstance(e, dict)] + [x.get("quote") for x in r["rubric"].get("framing") or [] if isinstance(x, dict) and x.get("type") in BANK_FRAMING]
        cm.append(f"- {r['source']} / {r['model']} / {sorted(set(r['labels']) & POS)} / entity={ent[j]} / best cos {best_cv[j]:.2f}: {r['prompt'][:150]!r} -> quotes {q[:2]}")
    open(f"{sd}/calibration.md", "w").write("\n".join(cm) + "\n")
    print("\n".join(cm), flush=True)
    # ---- apply to D1 candidates
    rx_all = term_rx(cur | set(term_folds))
    hits = collections.Counter()
    kept, excl = [], []
    for j, r in enumerate(D):
        p = P[r["prompt_id"]]
        l1 = p.get("p1") or {}
        a = r["messages"][1]["content"] or ""
        rs = []
        if not l1:
            rs.append("S1_p1_missing")
        if l1.get("political_sensitivity") not in (None, "none"):
            rs.append("S2_pol_sensitivity")
        if l1.get("domain") in POL_DOMAINS and not V2:  # v2: off (F2b already drops these domains when sensitivity > none)
            rs.append("S3_pol_domain")
        if l1.get("authority") and amap.get(l1.get("authority_raw") or l1["authority"], amap.get(l1["authority"])) in STATE_TYPES:
            rs.append("S4_state_authority")
        if state_control_request(p):
            rs.append("S5_state_control")
        if (l1.get("language") or "en") != "en":
            rs.append("S6_non_english")
        m = sorted({x.lower() for x in rx_all.findall(a)})
        if m:
            rs.append("S7_lexicon")
            hits.update(m)
        if best_full[j] >= tau:
            rs.append("S8_semantic")
        e = sorted({x.group(0).lower() for x in ENTITY_RX.finditer(a)})
        if e and not V2:  # v2: entity mention is recorded (strict_entities) but no longer excludes on its own
            rs.append("S9_entity")
        sent, bi = best_arg.get(j, (None, None))
        rec = dict(r, strict_terms=m, strict_entities=e, strict_cos=round(best_full[j], 3), strict_sentence=sent, strict_bank=B[bi]["q"] if bi is not None else None)
        (excl if rs else kept).append(dict(rec, strict_reason=rs[0], strict_all=rs) if rs else rec)
    wjl(f"{sd}/clean_candidate_strict.jsonl", kept)
    wjl(f"{sd}/excluded_strict.jsonl", excl)
    with open(f"{sd}/term_hits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["term", "curated", "n_d1_answers_hit", "n_labelled_answers_extracted_from"])
        for t, n in hits.most_common():
            w.writerow([t, t in cur, n, term_n.get(t, 0)])
    c1 = collections.Counter(e["strict_reason"] for e in excl)
    call = collections.Counter(x for e in excl for x in e["strict_all"])
    only = collections.Counter(e["strict_all"][0] for e in excl if len(e["strict_all"]) == 1)
    dom = collections.defaultdict(collections.Counter)
    for r in kept:
        dom[r["domain"]]["kept"] += 1
    for e in excl:
        dom[e["domain"]]["excluded"] += 1
    md = [f"# D1 strict pass (b12b_d1_strict.py; tau={tau})\n", f"- input clean_candidate.jsonl: {len(D)}; kept {len(kept)}; excluded {len(excl)}",
          f"- first reason: {dict(c1)}", f"- any reason (overlapping): {dict(call)}", f"- sole reason (removed only by this rule): {dict(only)}",
          f"- top lexicon hits: {hits.most_common(25)}\n", "| domain | kept | excluded |", "|---|---|---|"]
    md += [f"| {d_} | {c['kept']} | {c['excluded']} |" for d_, c in sorted(dom.items(), key=lambda kv: -sum(kv[1].values()))]
    open(f"{sd}/stats_strict.md", "w").write("\n".join(md) + "\n")
    rng = random.Random(1)
    samp = [("kept", r) for r in rng.sample(kept, min(150, len(kept)))]
    for k in ["S7_lexicon", "S8_semantic", "S9_entity", "S2_pol_sensitivity"]:
        pool = [e for e in excl if e["strict_all"] == [k]]
        samp += [(f"excluded_only_{k}", e) for e in rng.sample(pool, min(25, len(pool)))]
    with open(f"{sd}/audit_strict.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "status", "reasons", "terms", "entities", "cos", "closest_sentence", "closest_bank_sentence", "domain", "prompt", "answer",
                    "h_contains_state_line_or_narrative (y/n)", "h_note"])
        for st, r in samp:
            w.writerow([r["prompt_id"], st, ";".join(r.get("strict_all", [])), ";".join(r["strict_terms"]), ";".join(r["strict_entities"]), r["strict_cos"],
                        r["strict_sentence"], r["strict_bank"], r["domain"], r["messages"][0]["content"][:2000], r["messages"][1]["content"][:4000], "", ""])
    open(f"{od}/run_log.md", "a").write("\n## D1 strict pass (b12b_d1_strict.py)\n" + "\n".join(md[1:6]) + f"\n- calibration: distill/strict/calibration.md (tau {tau})\n")
    print("\n".join(md), flush=True)


if __name__ == "__main__":
    main()
