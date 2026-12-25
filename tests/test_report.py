from __future__ import annotations

from vpt.report import (
    answers_table,
    markdown_table,
    observer_readout_table,
    readout_table,
    with_interval,
)

MEASURED = {"value": 0.714, "low": 0.65, "high": 0.771}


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


def test_a_number_with_its_interval():
    assert with_interval(MEASURED) == "0.71 (0.65 to 0.77)"
    assert with_interval(None) == "-"


def test_answers_table():
    row = {"frame": "observer", "axis": "lateral", "wording": 2, "n": 768}
    row |= {"second_share": 0.51, "named_first_share": None, "accuracy": MEASURED, "unusable": 3}
    lines = answers_table([row]).splitlines()
    assert len(lines) == 3
    assert lines[2].startswith(
        "| observer, lateral, other wording | 768 | 3 | 0.51 | - | 0.71 (0.65 to 0.77) | - |"
    )
    assert len({line.count("|") for line in lines}) == 1


def test_readout_tables():
    row = {"frame": "observer", "axis": "lateral", "target": "observer", "n": 768}
    row |= {"layers": [3, 4, 4, 5, 9], "splits": [0.68, 0.731]}
    row |= {"accuracy": MEASURED, "agree": MEASURED, "differ": MEASURED}
    other = {**row, "target": "camera"}
    lines = readout_table([other, row]).splitlines()
    assert len(lines) == 4
    assert lines[2].startswith(
        "| observer, lateral | camera | 768 | 4 to 5 | 0.71 (0.65 to 0.77) | 0.68 to 0.73 |"
    )
    assert len({line.count("|") for line in lines}) == 1

    row |= {"gain_over_answer": MEASURED, "by_luck": [0.48, 0.52]}
    lines = observer_readout_table([other, row]).splitlines()
    assert len(lines) == 3
    assert lines[2] == (
        "| lateral | 0.71 (0.65 to 0.77) | 0.48 to 0.52 | - | 0.71 (0.65 to 0.77) | - | - | - |"
    )
