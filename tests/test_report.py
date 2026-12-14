from __future__ import annotations

from vpt.report import markdown_table


def _result(model: str, accuracy: float) -> dict:
    return {
        "model": model,
        "summary": [
            {
                "frame": "observer",
                "axis": "lateral",
                "congruent": False,
                "n": 50,
                "correct": int(accuracy * 50),
                "invalid": 2,
                "accuracy": accuracy,
                "ci_low": 0.1,
                "ci_high": 0.3,
            }
        ],
    }


def test_one_row_per_model_and_cell():
    lines = markdown_table([_result("a", 0.2), _result("b", 0.8)]).splitlines()
    assert lines[0].startswith("| model | frame | axis | congruent |")
    assert lines[2] == "| a | observer | lateral | no | 50 | 0.20 | [0.10, 0.30] | 2 |"
    assert lines[3].startswith("| b | observer | lateral | no | 50 | 0.80 |")
    assert len(lines) == 4


def test_empty_results_give_just_the_header():
    assert len(markdown_table([]).splitlines()) == 2
