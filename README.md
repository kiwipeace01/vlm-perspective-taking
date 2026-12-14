# vlm-perspective-taking

A small benchmark and probing toolkit for one question: when a vision-language model is asked about a scene from someone else's point of view, does it take that view, or does it answer from the camera's?

![A top-down scene with a black arrow pointing down, a green circle to its upper left and a blue square below](docs/example.png)

The black arrow is the observer. Here it points down the image, so the green circle is to its left as the image shows it, but on its right from where the arrow stands. Every scene is asked about in both frames:

| frame | question | answer |
|---|---|---|
| camera | In the image, is the green circle to the left or to the right of the black arrow? | left |
| observer | Imagine you are standing at the black arrow and facing the way it points. Is the green circle on your left or on your right? | right |
| camera | In the image, is the green circle above or below the black arrow? | above |
| observer | Imagine you are standing at the black arrow and facing the way it points. Is the green circle in front of you or behind you? | behind |

A scene where the two frames give different answers is *incongruent*, and those are the trials that need perspective-taking. A model that reads the answer straight off the image gets every one of them wrong.

Scenes are generated rather than collected, so the ground truth is exact and a dataset is fully determined by its seed. The task is loosely based on the object perspective-taking test from spatial cognition research (Hegarty & Waller, 2004), where people imagine standing at one object in a top-down array and point to another.

## Status

Work in progress. Scene generation, scoring, the reference baselines, the Hugging Face adapter and the probing pipeline all run and are covered by tests. The adapter has so far only been run on the tiny randomly initialised model that the tests build, so there are no results on real models in this repo yet.

## Install

Needs Python 3.10 or newer.

```bash
pip install -e ".[dev,probes]"      # scenes, scoring, probes and tests
pip install -e ".[dev,probes,hf]"   # plus torch and transformers, for real models
```

## Usage

```bash
vpt generate --out data/v0 --n-scenes 200 --seed 0
vpt eval --data data/v0 --model camera-frame --out results/camera-frame.json
vpt report results/*.json
```

`camera-frame` is a reference baseline, not a model. It never looks at the image. It reads the ground truth and always answers in the image's frame, so its scores show what complete egocentric bias looks like:

| model | frame | axis | congruent | n | accuracy | 95% CI | invalid |
|---|---|---|---|---:|---:|---|---:|
| camera-frame | camera | lateral | no | 105 | 1.00 | [0.96, 1.00] | 0 |
| camera-frame | camera | lateral | yes | 95 | 1.00 | [0.96, 1.00] | 0 |
| camera-frame | camera | sagittal | no | 100 | 1.00 | [0.96, 1.00] | 0 |
| camera-frame | camera | sagittal | yes | 100 | 1.00 | [0.96, 1.00] | 0 |
| camera-frame | observer | lateral | no | 105 | 0.00 | [0.00, 0.04] | 0 |
| camera-frame | observer | lateral | yes | 95 | 1.00 | [0.96, 1.00] | 0 |
| camera-frame | observer | sagittal | no | 100 | 0.00 | [0.00, 0.04] | 0 |
| camera-frame | observer | sagittal | yes | 100 | 1.00 | [0.96, 1.00] | 0 |

The other baselines are `random`, which sits at about 50% everywhere, and `oracle`, which returns the ground truth and is only there to check the pipeline.

To evaluate a model:

```bash
vpt eval --data data/v0 --model hf:<model id> --out results/<name>.json
```

`<model id>` is a Hugging Face hub id or a local directory. The adapter expects a model that loads with `AutoModelForImageTextToText` and ships a chat template. It asks each question in the model's own chat format and decodes greedily.

## Probing

```bash
vpt extract --data data/v0 --model hf:<model id> --out activations/<name>.npz
vpt probe --data data/v0 --activations activations/<name>.npz --out results/<name>-probes.json
```

`extract` saves the activations at the last prompt token, which is the position the model predicts its answer from, for the embedding output and every layer. `probe` then fits two logistic-regression probes per layer and question type, with 5-fold cross-validation: one for the camera-frame relation and one for the observer-frame relation. It prints the best layer for each and writes all layers to the JSON file.

The number to look at is the observer-frame probe, split by congruence. A probe that has only picked up the image-frame relation cannot beat chance on the observer-frame target overall, because whichever way it maps the image onto an answer, it is right on one kind of scene and wrong on the other. A layer carries the observer's view only if that probe is accurate on congruent and incongruent scenes alike.

## To do

- first numbers on two or three small open models
- probe accuracy split by whether the model's own answer was right, which is the comparison all of this is for
- accuracy against angular disparity (how far the arrow is turned away from image-up)
- mirror consistency: flip the image and the left/right answer has to flip with it
- 3D scenes rendered in Unity in place of the flat map

## Development

```bash
ruff check . && ruff format --check .
pytest
```

The tests that load a model build a tiny random LLaVA on disk, so they need the `hf` extra but no download. Without it they are skipped.

The figure at the top is rendered by `python docs/make_example.py`.

## Background

- Gazak, Swindle & Fletcher, [Sophon: A Procedural Diagnostic for Spatial Reasoning in Vision-Language Models](https://arxiv.org/abs/2611.14838). Their probes recover spatial information that the models' answers don't use. The probing plan here applies the same idea to perspective-taking.
- [Egocentric Bias in Vision-Language Models](https://arxiv.org/abs/2602.15892) (FlipSet) and [ViewSpatial-Bench](https://arxiv.org/abs/2505.21500), two behavioural benchmarks for perspective-taking.
- Hegarty & Waller (2004). A dissociation between mental rotation and perspective-taking spatial abilities. *Intelligence*, 32(2), 175-191.

## License

MIT
