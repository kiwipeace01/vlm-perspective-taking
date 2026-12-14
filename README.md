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

Work in progress. What runs today: scene generation, the four question types, scoring, three reference baselines and the linear-probe utilities, all covered by tests. What doesn't exist yet: the Hugging Face model adapter (`src/vpt/models/hf.py` is a stub) and activation extraction. There are no model results in this repo yet.

## Install

Needs Python 3.10 or newer.

```bash
pip install -e ".[dev,probes]"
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

## Probing

`vpt.probes` fits a logistic-regression probe on one feature matrix per layer and reports held-out accuracy. The split is grouped by scene, because the four questions about a scene share an image and a plain random split would leak test images into training.

The experiment this is for: on incongruent trials that a model gets wrong, check whether the observer-frame answer can still be decoded from its activations, and at which layers.

## To do

- Hugging Face adapter, then first numbers on two or three small open models
- activation extraction, and probes for both frames' answers at every layer
- accuracy against angular disparity (how far the arrow is turned away from image-up)
- mirror consistency: flip the image and the left/right answer has to flip with it
- 3D scenes rendered in Unity in place of the flat map

## Development

```bash
ruff check . && ruff format --check .
pytest
```

The figure at the top is rendered by `python docs/make_example.py`.

## Background

- Gazak, Swindle & Fletcher, [Sophon: A Procedural Diagnostic for Spatial Reasoning in Vision-Language Models](https://arxiv.org/abs/2611.14838). Their probes recover spatial information that the models' answers don't use. The probing plan here applies the same idea to perspective-taking.
- [Egocentric Bias in Vision-Language Models](https://arxiv.org/abs/2602.15892) (FlipSet) and [ViewSpatial-Bench](https://arxiv.org/abs/2505.21500), two behavioural benchmarks for perspective-taking.
- Hegarty & Waller (2004). A dissociation between mental rotation and perspective-taking spatial abilities. *Intelligence*, 32(2), 175-191.

## License

MIT
