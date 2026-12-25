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


def test_analyze(tmp_path, capsys):
    data, out = tmp_path / "data", tmp_path / "oracle.json"
    main(["generate", "--out", str(data), "--n-scenes", "16", "--balanced"])
    main(["eval", "--data", str(data), "--model", "camera-frame", "--out", str(out)])

    capsys.readouterr()
    assert main(["analyze", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "### camera-frame" in printed
    assert "| observer, lateral | 64 | 0 | 0.50 | 0.50 | 0.50 (0.50 to 0.50) |" in printed


def test_analyze_needs_a_balanced_dataset(tmp_path):
    data, out = tmp_path / "data", tmp_path / "oracle.json"
    main(["generate", "--out", str(data), "--n-scenes", "4"])
    main(["eval", "--data", str(data), "--model", "oracle", "--out", str(out)])
    with pytest.raises(SystemExit, match="not from a balanced dataset"):
        main(["analyze", str(out)])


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
    assert main([*args, "--folds", "3", "--repeats", "2"]) == 0
    assert "| question | read out |" in capsys.readouterr().out

    payload = json.loads(out.read_text())
    assert (payload["folds"], payload["repeats"]) == (3, 2)
    assert all(len(row["layers"]) == 3 * 2 for row in payload["readout"])
    assert len(payload["readout"]) == 4 * 4  # question types x targets
    assert len(payload["layers"]) == 4 * 4 * 4  # and layers


def test_answers_and_activations_in_one_go(tiny_vlm, tmp_path, capsys):
    pytest.importorskip("sklearn")
    data = tmp_path / "data"
    results, activations = tmp_path / "tiny.json", tmp_path / "tiny.npz"
    out = tmp_path / "probes.json"
    main(["generate", "--out", str(data), "--n-scenes", "16", "--balanced"])
    run = ["eval", "--data", str(data), "--model", f"hf:{tiny_vlm}", "--out", str(results)]
    assert main([*run, "--activations", str(activations)]) == 0

    args = ["probe", "--data", str(data), "--activations", str(activations), "--out", str(out)]
    assert main([*args, "--results", str(results), "--folds", "3", "--repeats", "2"]) == 0
    observer = [
        row
        for row in json.loads(out.read_text())["readout"]
        if (row["frame"], row["target"]) == ("observer", "observer")
    ]
    assert len(observer) == 2
    assert all("gain_over_answer" in row for row in observer)
