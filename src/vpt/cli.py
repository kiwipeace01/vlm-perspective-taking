"""Command line entry point."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from vpt.dataset import generate, load
from vpt.evaluate import evaluate, save_results
from vpt.models import build_model
from vpt.report import markdown_table
from vpt.scenes import BALANCED, SceneConfig

_HF_HELP = "hf:<model id or local path>, or untrained:<...> for random weights"
_MODEL_HELP = f"random | camera-frame | oracle | {_HF_HELP}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vpt",
        description="Evaluate visual perspective-taking in vision-language models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    gen = commands.add_parser("generate", help="render scenes and write the question set")
    gen.add_argument("--out", type=Path, required=True, help="dataset directory to create")
    gen.add_argument("--n-scenes", type=int, default=192, help="a multiple of 16 with --balanced")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--distractors", type=int, default=1, help="distractor shapes per scene")
    gen.add_argument(
        "--balanced",
        action="store_true",
        help="draw every scene in four versions, take away the shortcuts and add control questions",
    )

    run = commands.add_parser("eval", help="run a model over a dataset")
    run.add_argument("--data", type=Path, required=True, help="dataset directory")
    run.add_argument("--model", required=True, help=_MODEL_HELP)
    run.add_argument("--out", type=Path, required=True, help="where to write the results JSON")
    run.add_argument("--activations", type=Path, help="also save activations to this .npz file")

    rep = commands.add_parser("report", help="print a markdown table from result files")
    rep.add_argument("results", type=Path, nargs="+")

    ana = commands.add_parser("analyze", help="measure the answers on a balanced dataset")
    ana.add_argument("results", type=Path, nargs="+", help="results JSON files from `eval`")

    ext = commands.add_parser("extract", help="cache a model's activations for a dataset")
    ext.add_argument("--data", type=Path, required=True, help="dataset directory")
    ext.add_argument("--model", required=True, help=_HF_HELP)
    ext.add_argument("--out", type=Path, required=True, help="where to write the .npz file")

    prb = commands.add_parser("probe", help="fit linear probes on cached activations")
    prb.add_argument("--data", type=Path, required=True, help="dataset directory")
    prb.add_argument(
        "--activations", type=Path, required=True, help=".npz file from `eval` or `extract`"
    )
    prb.add_argument("--out", type=Path, required=True, help="where to write the results JSON")
    prb.add_argument("--results", type=Path, help="the model's own answers, to compare with")
    prb.add_argument("--folds", type=int, default=5, help="cross-validation folds")
    prb.add_argument(
        "--repeats", type=int, default=10, help="ways of dividing the scenes to average over"
    )
    prb.add_argument(
        "--shuffles", type=int, default=0, help="also fit to random answers this often (slow)"
    )

    return parser


class _Progress:
    """Says every now and then how far a long run is."""

    def __init__(self, every: int = 50) -> None:
        self._every = every
        self._start = time.monotonic()

    def __call__(self, done: int) -> None:
        if done % self._every == 0:
            seconds = (time.monotonic() - self._start) / done
            print(f"{done} images, {seconds:.1f} s each", file=sys.stderr, flush=True)


def _extract(args: argparse.Namespace) -> None:
    from vpt.activations import extract, save_activations

    item_ids, features = extract(build_model(args.model), args.data)
    path = save_activations(args.out, item_ids, features)
    print(f"wrote {features.shape[1]} layers for {len(item_ids)} questions to {path}")


def _analyze(args: argparse.Namespace) -> None:
    from vpt.analysis import measure
    from vpt.report import answers_table

    for path in args.results:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not results["dataset"].get("balanced"):
            raise SystemExit(
                f"{path} is not from a balanced dataset, see `vpt generate --balanced`"
            )
        print(f"### {results['model']}\n\n{answers_table(measure(results['records']))}\n")


def _probe(args: argparse.Namespace) -> None:
    from vpt.activations import load_activations
    from vpt.probing import best_readout, run_probes
    from vpt.report import observer_readout_table, readout_table

    _, items = load(args.data)
    item_ids, features = load_activations(args.activations)
    records = None
    if args.results:
        records = json.loads(args.results.read_text(encoding="utf-8"))["records"]
    readout = best_readout(
        items,
        item_ids,
        features,
        records,
        n_splits=args.folds,
        repeats=args.repeats,
        shuffles=args.shuffles,
    )
    payload = {
        "activations": str(args.activations),
        "folds": args.folds,
        "repeats": args.repeats,
        "shuffles": args.shuffles,
        "readout": readout,
        "layers": run_probes(items, item_ids, features, n_splits=args.folds),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(readout_table(readout))
    print()
    print(observer_readout_table(readout))


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "generate":
        cfg = replace(BALANCED if args.balanced else SceneConfig(), n_distractors=args.distractors)
        items = generate(args.out, args.n_scenes, seed=args.seed, cfg=cfg, balanced=args.balanced)
        images = len({item.image for item in items})
        print(f"wrote {images} images and {len(items)} questions to {args.out}")
    elif args.command == "eval":
        model = build_model(args.model)
        results = evaluate(model, args.data, args.activations, progress=_Progress())
        save_results(results, args.out)
        print(markdown_table([results]))
    elif args.command == "report":
        results = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
        print(markdown_table(results))
    elif args.command == "analyze":
        _analyze(args)
    elif args.command == "extract":
        _extract(args)
    elif args.command == "probe":
        _probe(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
