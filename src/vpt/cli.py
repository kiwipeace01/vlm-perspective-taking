"""Command line entry point."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from vpt.dataset import generate
from vpt.evaluate import evaluate, save_results
from vpt.models import build_model
from vpt.report import markdown_table
from vpt.scenes import SceneConfig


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
    run.add_argument(
        "--model", required=True, help="random | camera-frame | oracle | hf:<model id>"
    )
    run.add_argument("--out", type=Path, required=True, help="where to write the results JSON")

    rep = commands.add_parser("report", help="print a markdown table from result files")
    rep.add_argument("results", type=Path, nargs="+")

    return parser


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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
