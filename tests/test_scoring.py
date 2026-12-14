from __future__ import annotations

import pytest

from vpt.scoring import parse_answer, summarize, wilson_interval


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("left", "left"),
        ("Left.", "left"),
        ("It is on your RIGHT", "right"),
        ("The answer is: left\n", "left"),
        ("left or right", None),  # both options
        ("I cannot tell", None),  # neither
        ("leftover", None),  # not a whole word
        ("", None),
    ],
)
def test_parse_answer(text, expected):
    assert parse_answer(text, ("left", "right")) == expected


def test_parse_answer_front_behind():
    assert parse_answer("In front of me.", ("front", "behind")) == "front"
    assert parse_answer("Behind", ("front", "behind")) == "behind"


def test_wilson_interval():
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)

    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(20, 20)
    assert high == pytest.approx(1.0)
    assert 0.8 < low < 1.0


def test_summarize_groups_by_cell():
    def record(frame, congruent, parsed, correct):
        return {
            "frame": frame,
            "axis": "lateral",
            "congruent": congruent,
            "parsed": parsed,
            "correct": correct,
        }

    records = [
        record("observer", True, "left", True),
        record("observer", True, "right", False),
        record("observer", False, None, False),
        record("camera", True, "left", True),
    ]
    summary = {(c["frame"], c["congruent"]): c for c in summarize(records)}

    assert summary["observer", True]["n"] == 2
    assert summary["observer", True]["accuracy"] == pytest.approx(0.5)
    assert summary["observer", False]["invalid"] == 1
    assert summary["observer", False]["accuracy"] == 0.0
    assert summary["camera", True]["accuracy"] == 1.0
