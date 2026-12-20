import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm_extract import grounded, norm, parse_json, select_context, MISSING

DOC = norm("Instructor: Dr. Jane Roe, Associate Professor\nOffice: Room 508\nPhone: 603-555-0100\nLate work loses 10% per day.")


def test_grounded_accepts_verbatim_and_light_variation():
    assert grounded("Dr. Jane Roe", DOC)
    assert grounded("associate professor", DOC)
    assert grounded("603-555-0100", DOC)


def test_grounded_blocks_hallucinations():
    assert not grounded("Prof. John Smith", DOC)
    assert not grounded("Monday 3-5pm in Room 212", DOC)


def test_parse_json_fills_missing_and_salvages_truncated_output():
    assert parse_json('{"a": "x"}', ["a", "b"]) == {"a": "x", "b": MISSING}
    assert parse_json('Sure! {"a": "x", "b": "unterminated', ["a", "b"])["a"] == "x"
    assert parse_json("no json here", ["a"]) == {"a": MISSING}
    assert parse_json('{"a": ["x", "y"], "b": null}', ["a", "b"]) == {"a": "x; y", "b": MISSING}


def test_select_context_keeps_header_and_relevant_windows_within_budget():
    text = "COURSE 101\n" + "\n".join(f"filler line {i}" for i in range(200)) + "\nLate work policy: no extensions\n"
    ctx = select_context(text, r"late|extension", 400)
    assert ctx.startswith("COURSE 101") and "no extensions" in ctx
