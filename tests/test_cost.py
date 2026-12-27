"""Tests for the cost log. A fake client stands in for Gemini, so nothing is sent or paid."""
import csv
from types import SimpleNamespace

import pytest

import cost_log
import rag
from eval_cost import RAG_CHANGES, SHORT_PROMPT, VARIANTS, ask, grade, pick_questions, unfinished_run


class FakeGemini:
    def __init__(self, usage):
        self.models = self
        self.usage = usage

    def generate_content(self, **kwargs):
        return SimpleNamespace(text="An answer [1].", usage_metadata=self.usage)


USAGE = SimpleNamespace(prompt_token_count=900, cached_content_token_count=None,
                        candidates_token_count=80, thoughts_token_count=None)
CHUNK = {"doc": "gdpr_2016_679_en.pdf", "page": 7, "text": "secret source text", "score": 0.9}


@pytest.fixture(autouse=True)
def log_off_after_test():
    yield
    cost_log.stop()


def test_log_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert rag.generate("What is this?", [CHUNK], FakeGemini(USAGE)) == "An answer [1]."
    assert list(tmp_path.iterdir()) == []


def test_each_call_is_one_row_without_any_text(tmp_path):
    path = tmp_path / "calls.csv"
    cost_log.start(path, "run1", "baseline")
    cost_log.set_request("gd01")
    rag.translate_query("my private question", FakeGemini(USAGE))
    rag.generate("my private question", [CHUNK], FakeGemini(USAGE))
    cost_log.save_request()
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [(r["request_id"], r["call_no"], r["step"]) for r in rows] == [
        ("gd01", "1", "translate"), ("gd01", "2", "answer")]
    assert (rows[1]["input_tokens"], rows[1]["output_tokens"], rows[1]["cached_tokens"]) == ("900", "80", "0")
    content = path.read_text(encoding="utf-8")
    assert "private" not in content and "secret" not in content and "An answer" not in content


def test_missing_token_counts_stop_the_measurement(tmp_path):
    cost_log.start(tmp_path / "calls.csv", "run1", "baseline")
    with pytest.raises(ValueError):
        rag.generate("What is this?", [CHUNK], FakeGemini(None))


def test_failed_try_is_not_counted(tmp_path):
    path = tmp_path / "calls.csv"
    cost_log.start(path, "run1", "baseline")
    tries = []

    def fails_once(text):
        tries.append(text)
        rag.translate_query(text, FakeGemini(USAGE))
        if len(tries) == 1:
            raise RuntimeError("429 limit")
        return "answer"

    assert ask({"id": "ai01", "question": "q"}, fails_once, wait=lambda s: None) == ("answer", "")
    assert len(tries) == 2
    assert [r["call_no"] for r in csv.DictReader(path.open(encoding="utf-8"))] == ["1"]


def test_k_limits_the_chunks_gemini_reads(monkeypatch):
    chunks = [{**CHUNK, "page": p, "score": 1 - p / 100} for p in range(1, 9)]
    monkeypatch.setattr(rag, "retrieve", lambda q, e, c, k=5: chunks[:k])
    for k in (3, 5):
        r = rag.answer("What is this?", None, None, FakeGemini(USAGE), translate=True, k=k)
        assert len(r["chunks"]) == k


def test_small_sample_is_spread_over_all_questions():
    assert pick_questions(list(range(80)), 10) == [0, 8, 16, 24, 32, 40, 48, 56, 64, 72]
    assert len(pick_questions(list(range(80)), 0)) == 80


def test_grade_needs_the_correct_page_to_be_cited():
    q = {"type": "answerable", "doc": CHUNK["doc"], "correct_pages": [7]}
    assert grade(q, {"refused": False, "chunks": [CHUNK], "cited": [1]})["correct_page_cited"] == 1
    assert grade(q, {"refused": False, "chunks": [CHUNK], "cited": []})["correct_page_cited"] == 0


def test_variant_changes_exist_in_rag_and_keep_the_refusal_sentence():
    for variant, changes in RAG_CHANGES.items():
        assert variant in VARIANTS
        assert all(hasattr(rag, name) for name in changes)
    assert rag.NOT_FOUND in SHORT_PROMPT and len(SHORT_PROMPT) < len(rag.SYSTEM_PROMPT) / 2


def test_resume_finds_the_biggest_run_and_skips_failed_questions():
    def row(run, rid, error="0", variant="top3"):
        return {"run_id": run, "variant": variant, "request_id": rid, "error": error}

    rows = [row("r1", "a"), row("r1", "b"), row("r1", "c", error="1"), row("r2", "a"),
            row("r3", "x", variant="baseline")]
    assert unfinished_run(rows, "top3") == ("r1", {"a", "b"})
    with pytest.raises(ValueError):
        unfinished_run(rows, "short_prompt")
