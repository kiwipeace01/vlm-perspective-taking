from __future__ import annotations

import json

import pytest

from vpt.cli import main


def test_generate_eval_report(tmp_path, capsys):
    data = tmp_path / "data"
    assert main(["generate", "--out", str(data), "--n-scenes", "10", "--seed", "1"]) == 0
    assert (data / "items.jsonl").exists()

    results = []
    for model in ("random", "camera-frame"):
        path = tmp_path / f"{model}.json"
        assert main(["eval", "--data", str(data), "--model", model, "--out", str(path)]) == 0
        results.append(str(path))

    capsys.readouterr()
    assert main(["report", *results]) == 0
    table = capsys.readouterr().out
    assert "| random |" in table
    assert "| camera-frame |" in table


def test_extract_and_probe(tiny_vlm, tmp_path, capsys):
    pytest.importorskip("sklearn")
    data = tmp_path / "data"
    activations = tmp_path / "activations" / "tiny.npz"
    out = tmp_path / "results" / "tiny-probes.json"
    main(["generate", "--out", str(data), "--n-scenes", "40", "--seed", "2"])

    model = f"hf:{tiny_vlm}"
    assert main(["extract", "--data", str(data), "--model", model, "--out", str(activations)]) == 0
    assert activations.exists()

    capsys.readouterr()
    args = ["probe", "--data", str(data), "--activations", str(activations), "--out", str(out)]
    assert main([*args, "--folds", "2"]) == 0
    assert "| frame | axis | probe target |" in capsys.readouterr().out

    payload = json.loads(out.read_text())
    assert payload["folds"] == 2
    assert len(payload["rows"]) == 4 * 2 * 4  # question types x targets x layers
