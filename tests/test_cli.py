from __future__ import annotations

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
