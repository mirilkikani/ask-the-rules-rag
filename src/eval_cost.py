"""Measure what a question costs, and whether the answers stay good when it gets cheaper.

Usage:
    python src/eval_cost.py --limit 10                 # first check: 10 questions, today's setup
    python src/eval_cost.py --variant top3             # one variant, all 80 questions

Variants:
    baseline       today's app: question + translation, 5 chunks
    top3           question + translation, only 3 chunks
    no_translate   question only, 5 chunks

Writes token counts (calls.csv) and right/wrong flags (answers.csv) to eval/cost/. No text is saved.
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cost_log

QUESTIONS = Path("eval/questions.jsonl")
OLD_ANSWERS = Path("eval/results/answers_500_translate.csv")
OUT_DIR = Path("eval/cost")
WAIT_SECONDS = 5          # pause between questions (free tier rate limit)
VARIANTS = {
    "baseline": {"translate": True, "k": 5},
    "top3": {"translate": True, "k": 3},
    "no_translate": {"translate": False, "k": 5},
}
ANSWER_FIELDS = ["run_id", "variant", "request_id", "type", "lang", "cross_language", "refused",
                 "correct_page_retrieved", "correct_page_cited", "error"]


def pick_questions(questions, limit):
    """Spread a small sample over the whole list, so it holds every kind of question."""
    if not limit or limit >= len(questions):
        return questions
    return [questions[i * len(questions) // limit] for i in range(limit)]


def grade(q, r):
    """Same rules as eval_answers.py: was a correct page found, and was it cited?"""
    def is_correct(c):
        return q["type"] == "answerable" and c["doc"] == q["doc"] and c["page"] in q["correct_pages"]

    return {
        "refused": int(r["refused"]),
        "correct_page_retrieved": int(any(is_correct(c) for c in r["chunks"])),
        "correct_page_cited": int(any(is_correct(r["chunks"][n - 1]) for n in r["cited"])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--limit", type=int, default=0, help="number of questions (0 = all 80)")
    args = parser.parse_args()

    import chromadb                                     # slow imports, not needed for the tests
    from dotenv import load_dotenv
    from google import genai
    from sentence_transformers import SentenceTransformer

    from rag import COLLECTION, EMBED_MODEL, answer

    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.startswith("paste_"):
        sys.exit("Missing GEMINI_API_KEY in .env")

    questions = [json.loads(line) for line in QUESTIONS.open(encoding="utf-8")]
    questions = pick_questions(questions, args.limit)
    with OLD_ANSWERS.open(encoding="utf-8", newline="") as f:
        old = {row["id"]: row["answer"] for row in csv.DictReader(f)}

    embedder = SentenceTransformer(EMBED_MODEL)
    collection = chromadb.PersistentClient(path="chroma_db").get_collection(COLLECTION)
    client = genai.Client(api_key=api_key)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    cost_log.start(OUT_DIR / "calls.csv", run_id, args.variant)
    print(f"run {run_id}, variant {args.variant}, {len(questions)} questions\n")

    errors = correct = answerable = same_text = 0
    for i, q in enumerate(questions, start=1):
        cost_log.set_request(q["id"])
        row = {"run_id": run_id, "variant": args.variant, "request_id": q["id"], "type": q["type"],
               "lang": q["lang"], "cross_language": int(bool(q.get("cross_language"))), "error": 0}
        try:
            r = answer(q["question"], embedder, collection, client, **VARIANTS[args.variant])
            row.update(grade(q, r))
            answerable += q["type"] == "answerable"
            correct += row["correct_page_cited"]
            same_text += r["answer"].replace("\n", " ") == old.get(q["id"])
            print(f"[{i:2}/{len(questions)}] {q['id']}: ok")
        except Exception as e:  # noqa: BLE001
            row["error"] = 1
            errors += 1
            print(f"[{i:2}/{len(questions)}] {q['id']}: ERROR {str(e)[:120]}")
        cost_log.append_row(OUT_DIR / "answers.csv", ANSWER_FIELDS, row)
        time.sleep(WAIT_SECONDS)
    cost_log.stop()

    print(f"\nErrors: {errors}")
    print(f"Correct page cited: {correct}/{answerable} answerable questions")
    if args.variant == "baseline":
        print(f"Same answer text as in November: {same_text}/{len(questions)}")
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
