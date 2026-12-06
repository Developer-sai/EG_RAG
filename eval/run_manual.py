"""Extra experiment: an unseen 106-page document, asked in the interactive setting.

    python eval/run_manual.py                    # both generators, 15 questions
    python eval/run_manual.py --limit 3          # quick check

Document : data/extra/14_Civil_Service_Induction_Manual_2008_En.pdf  (public, not redistributed, git-ignored)
Questions: eval/questions_manual.jsonl  - 10 answerable (3 about annual leave worded differently) and 5 off-topic,
           each answerable question with a verbatim gold quote that this script checks before anything is run.
Settings : "S5"          the evaluated S5 (default ingestion, no interactive options), for comparison
           "S5_interactive"  the app's setting: short table rows grouped with their lead-in, deeper retrieval,
                       relevance check, evidence shown even when the NLI model cannot confirm the paraphrase

Writes results/manual/{runs/*.jsonl, summary.csv, per_question.csv, tables.md}. With 15 questions no significance
tests are run; every outcome is listed. The main 10-question results in results/ are not touched.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

import metrics
from common import CFG, gold_locations, judge_answer, judge_claim

from egrag import ROOT
from egrag.ingest import load_document
from egrag.llm import LLM
from egrag.pipeline import EGRAG
from egrag.retrieve import load_local_models

PDF = ROOT / "data" / "extra" / "14_Civil_Service_Induction_Manual_2008_En.pdf"
QUESTIONS = ROOT / "eval" / "questions_manual.jsonl"
OUT = ROOT / CFG["paths"]["results"] / "manual"
metrics.SHOWN_GROUNDED = {"grounded", "located"}      # in the interactive setting both are evidence the user sees


def run(rag: EGRAG, name: str, tag: str, llm: LLM, judge: LLM, questions: list[dict], by_id: dict) -> None:
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    path = OUT / "runs" / f"{tag}__{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            t0 = time.time()
            try:
                out = rag.answer(q["question"], "S5", llm)
                out["correct"] = judge_answer(judge, q, out.get("answer", ""))
                for c in out.get("claims", []):
                    if c.get("location"):
                        c["judge"] = judge_claim(judge, c["text"], by_id[c["location"]["pid"]].text)
            except Exception as err:
                out = {"system": "S5", "status": "error", "error": str(err), "claims": [], "correct": False}
                print(f"\n[{q['qid']}] {err}")
            out["wall_s"] = round(time.time() - t0, 2)
            out.update(qid=q["qid"], type=q["type"], answerable=q["answerable"])
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(f"\r{name:>15} {tag}: {i}/{len(questions)}", end="", flush=True)
    print(f"  -> {path.name}")


def score_all(questions: list[dict], golds: dict) -> pd.DataFrame:
    qmap, rows = {q["qid"]: q for q in questions}, []
    for path in sorted((OUT / "runs").glob("*.jsonl")):
        gen, name = path.stem.split("__")
        for line in path.open(encoding="utf-8"):
            rec = json.loads(line)
            if rec["qid"] not in qmap:
                continue
            rec.update(generator=gen, name=name)
            row = metrics.score(rec, qmap[rec["qid"]], golds[name][rec["qid"]])
            row["answer"] = (rec.get("answer") or "")[:140]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generators", nargs="+", default=list(CFG["models"]["generators"]))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = questions[: args.limit]
    plain, _ = load_document(PDF)                              # as in the evaluation
    grouped, _ = load_document(PDF, group_short=True)          # as in the app
    corpora = {"S5": plain, "S5_interactive": grouped}
    golds = {n: {q["qid"]: gold_locations(q, p) for q in questions} for n, p in corpora.items()}
    for n, g in golds.items():                                 # every gold quote must exist before anything is run
        missing = [q["qid"] for q in questions if q["answerable"] and not g[q["qid"]]]
        print(f"{n}: {len(corpora[n])} paragraphs; gold quote not found for {missing or 'none'}")
        if n == "S5_interactive" and missing:
            raise SystemExit("Fix the gold quotes first.")

    embedder, reranker, nli = load_local_models(CFG)
    judge = LLM(CFG["models"]["judge_manual"], CFG)     # the original judge model is no longer served by OpenRouter
    for tag in args.generators:
        llm = LLM(CFG["models"]["generators"][tag], CFG)
        run(EGRAG(plain, CFG, embedder, reranker, nli), "S5", tag, llm, judge, questions, {p.pid: p for p in plain})
        run(EGRAG(grouped, CFG, embedder, reranker, nli, interactive=True), "S5_interactive", tag, llm, judge,
            questions, {p.pid: p for p in grouped})

    df = score_all(questions, golds)
    df.to_csv(OUT / "per_question.csv", index=False)
    summ = metrics.summary(df)
    summ.to_csv(OUT / "summary.csv", index=False)
    with open(OUT / "tables.md", "w", encoding="utf-8") as f:
        f.write(f"# Civil Service manual, {len(questions)} questions\n\n## Summary\n\n{summ.round(3).to_markdown(index=False)}\n\n")
        for gen in df.generator.unique():
            d = df[df.generator == gen]
            cols = ["qid", "type", "system", "correct", "status", "para_hit", "false_grounding", "false_abstention"]
            f.write(f"## Every outcome, {gen}\n\n{d[cols].to_markdown(index=False)}\n\n")
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
