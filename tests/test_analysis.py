from __future__ import annotations

import pytest

from vpt import analysis
from vpt.evaluate import evaluate
from vpt.models import build_model
from vpt.models.base import Model, Reply

np = pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def answers(balanced_dir):
    """Records of the reference baselines on the balanced dataset."""
    names = ("oracle", "camera-frame", "random")
    return {name: evaluate(build_model(name), balanced_dir)["records"] for name in names}


class Leaning(Model):
    """Always says the first option.

    It leans towards the word named first, and a little towards the observer's answer.
    """

    name = "leaning"

    def answer(self, image, item) -> str:
        return item.options[0]

    def reply(self, image, items, *, activations=False):
        toward = [1.0 if item.observer_relation in ("right", "behind") else 0.0 for item in items]
        return [
            Reply(self.answer(image, item), lean=x + (9.0 if item.swapped else -9.0))
            for item, x in zip(items, toward, strict=True)
        ]


@pytest.mark.parametrize("axis", ["lateral", "sagittal"])
def test_answering_from_the_image_or_from_the_observer(answers, axis):
    image = analysis.select(answers["camera-frame"], "observer", axis)
    assert (analysis.agree(image), analysis.differ(image)) == (1.0, 0.0)
    assert analysis.follows_picture(image) == 1.0
    assert analysis.follows_observer(image) == 0.0

    oracle = analysis.select(answers["oracle"], "observer", axis)
    assert analysis.follows_picture(oracle) == 0.0
    assert analysis.follows_observer(oracle) == 1.0


def test_questions_about_the_image_are_not_about_the_observer(answers):
    data = analysis.select(answers["oracle"], "camera", "lateral")
    assert analysis.accuracy(data) == 1.0
    assert analysis.follows_picture(data) == 1.0
    assert analysis.follows_observer(data) == 0.0


def test_guessing_follows_neither(answers):
    data = analysis.select(answers["random"], "observer", "lateral")
    for statistic in (analysis.follows_picture, analysis.follows_observer):
        low, high = analysis.interval(data, statistic, draws=300)
        assert low <= 0 <= high
        assert -0.3 < statistic(data) < 0.3


def test_the_lean_shows_what_the_order_of_the_words_hides(balanced_dir):
    records = evaluate(Leaning(), balanced_dir)["records"]
    data = analysis.select(records, "observer", "lateral")
    assert analysis.accuracy(data) == 0.5
    assert analysis.leans_observer(data) == 1.0
    assert analysis.leans_picture(data) == 0.5


def test_ranking_score():
    positive = np.array([True, True, False, False])
    assert analysis.ranking_score(np.array([3.0, 2.0, 1.0, 0.0]), positive) == 1.0
    assert analysis.ranking_score(np.array([0.0, 1.0, 2.0, 3.0]), positive) == 0.0
    assert analysis.ranking_score(np.zeros(4), positive) == 0.5


def test_scenes_are_resampled_whole():
    # 20 scenes with 10 items each that are all right or all wrong. Treating the
    # 200 items as independent would give an interval of about 0.14.
    correct = np.repeat([0.0, 1.0] * 10, 10)
    data = {"group": np.repeat(np.arange(20), 10), "correct": correct}
    low, high = analysis.interval(data, analysis.accuracy, draws=1000)
    assert high - low > 0.35
    assert analysis.interval(data, analysis.accuracy, draws=1000) == (low, high)


def test_a_comparison_draws_the_same_scenes_for_both():
    rng = np.random.default_rng(0)
    data = {"group": np.arange(50), "correct": rng.integers(0, 2, 50).astype(float)}
    difference = analysis.interval(
        [data, data], lambda a, b: analysis.accuracy(a) - analysis.accuracy(b), draws=200
    )
    assert difference == (0.0, 0.0)


def test_one_row_per_type_of_question(answers):
    rows = analysis.measure(answers["oracle"], draws=20)
    kinds = [(row["frame"], row["axis"], row["wording"]) for row in rows]
    assert len(kinds) == len(set(kinds)) == 8
    assert all(row["accuracy"]["value"] == 1.0 for row in rows)


def test_the_image_baseline_by_angle(answers):
    rows = analysis.by_angle(answers["camera-frame"], "lateral")
    assert sum(row["n"] for row in rows) == 128
    assert all(row["accuracy"] == row["image"] for row in rows)
    assert rows[0]["image"] > 0.9 > 0.1 > rows[-1]["image"]


def test_answers_that_are_not_one_of_the_options_are_counted(answers):
    records = [{**record, "parsed": None, "correct": False} for record in answers["oracle"]]
    for row in analysis.measure(records, draws=20):
        assert row["unusable"] == row["n"]
        assert row["second_share"] is None


def test_a_favourite_word_and_the_order_of_the_options(answers):
    rows = analysis.measure(answers["oracle"], draws=20)
    for row in rows:
        assert row["unusable"] == 0
        if row["frame"] == "observer":
            assert row["second_share"] == row["named_first_share"] == 0.5


def test_comparing_two_models(answers):
    records = answers["oracle"], answers["camera-frame"]
    better = analysis.compare(*records, "lateral", draws=50)
    assert better == {"value": 1.0, "low": 1.0, "high": 1.0}
    same = analysis.compare(records[0], records[0], "lateral", draws=50)
    assert same == {"value": 0.0, "low": 0.0, "high": 0.0}
