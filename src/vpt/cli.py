"""Command line entry point."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from vpt.dataset import generate, load
from vpt.evaluate import evaluate, save_results
from vpt.models import build_model
from vpt.report import markdown_table
from vpt.scenes import SceneConfig

_MODEL_HELP = "random | camera-frame | oracle | hf:<model id or local path>"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vpt",
        description="Evaluate visual perspective-taking in vision-language models.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    gen = commands.add_parser("generate", help="render scenes and write the question set")
    gen.add_argument("--out", type=Path, required=True, help="dataset directory to create")
    gen.add_argument("--n-scenes", type=int, default=200)
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--distractors", type=int, default=1, help="distractor shapes per scene")

    run = commands.add_parser("eval", help="run a model over a dataset")
    run.add_argument("--data", type=Path, required=True, help="dataset directory")
    run.add_argument("--model", required=True, help=_MODEL_HELP)
    run.add_argument("--out", type=Path, required=True, help="where to write the results JSON")

    rep = commands.add_parser("report", help="print a markdown table from result files")
    rep.add_argument("results", type=Path, nargs="+")

    ext = commands.add_parser("extract", help="cache a model's activations for a dataset")
    ext.add_argument("--data", type=Path, required=True, help="dataset directory")
    ext.add_argument("--model", required=True, help="hf:<model id or local path>")
    ext.add_argument("--out", type=Path, required=True, help="where to write the .npz file")

    prb = commands.add_parser("probe", help="fit linear probes on cached activations")
    prb.add_argument("--data", type=Path, required=True, help="dataset directory")
    prb.add_argument("--activations", type=Path, required=True, help=".npz file from `extract`")
    prb.add_argument("--out", type=Path, required=True, help="where to write the results JSON")
    prb.add_argument("--folds", type=int, default=5, help="cross-validation folds")

    return parser


def _extract(args: argparse.Namespace) -> None:
    from vpt.activations import extract, save_activations

    item_ids, features = extract(build_model(args.model), args.data)
    path = save_activations(args.out, item_ids, features)
    print(f"wrote {features.shape[1]} layers for {len(item_ids)} questions to {path}")


def _probe(args: argparse.Namespace) -> None:
    from vpt.activations import load_activations
    from vpt.probing import markdown_summary, run_probes

    _, items = load(args.data)
    item_ids, features = load_activations(args.activations)
    rows = run_probes(items, item_ids, features, n_splits=args.folds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"activations": str(args.activations), "folds": args.folds, "rows": rows}
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(markdown_summary(rows))


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "generate":
        cfg = SceneConfig(n_distractors=args.distractors)
        items = generate(args.out, args.n_scenes, seed=args.seed, cfg=cfg)
        print(f"wrote {args.n_scenes} scenes and {len(items)} questions to {args.out}")
    elif args.command == "eval":
        results = evaluate(build_model(args.model), args.data)
        save_results(results, args.out)
        print(markdown_table([results]))
    elif args.command == "report":
        results = [json.loads(path.read_text(encoding="utf-8")) for path in args.results]
        print(markdown_table(results))
    elif args.command == "extract":
        _extract(args)
    elif args.command == "probe":
        _probe(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
