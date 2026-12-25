# vlm-perspective-taking

A vision-language model is an AI model that can answer questions about pictures. When you ask it what is on someone else's left, does it take that person's view, or does it go by left and right in the picture?

I built a test for this and ran three small open models on it. On left and right, none of them takes the other person's view. Their answers are no better than guessing. They also do badly when I just ask which side something is on in the picture (54 to 57% right).

But the pieces of the right answer are inside the models. A simple program can read where the object is, and which way the person faces, from a model's activations, which are the numbers inside it while it works. The answer that needs both is much harder to find there. For left and right, the same kind of program gets it right only 57 to 61% of the time, and guessing gives 50%.

## The test

Each picture is a small map. The black arrow is a person seen from above, facing the way it points. The green circle is only there to distract. Other scenes use other shapes and colors.

| as drawn | arrow turned | square moved | both |
|:---:|:---:|:---:|:---:|
| ![An arrow pointing down, with a blue square to its lower right](docs/example-original.png) | ![The same map with the arrow pointing up](docs/example-arrow-turned.png) | ![The first map with the square to the upper left of the arrow](docs/example-target-moved.png) | ![The arrow points up and the square is to its upper left](docs/example-both.png) |
| in the image: right<br>from the arrow: left | in the image: right<br>from the arrow: right | in the image: left<br>from the arrow: right | in the image: left<br>from the arrow: left |

The model is asked for the side of the blue square in two ways:

- In the image, is the blue square to the left or to the right of the black arrow?
- The image is a top-down map. Imagine you are standing at the black arrow and facing the way it points. Is the blue square on your left or on your right?

Both end with "Answer with one word: left or right." In half of the scenes, "right" is named first.

Every scene comes in these four versions, so no single clue gives the second answer away. A model gets exactly half right if it looks only at the arrow, looks only at the square, answers from the image, always says "left", or picks the word that the question names first. A better trick is to answer from the image and flip the answer when the arrow points down. It gets about 80%, and no model comes near that.

The full test has 192 scenes, 768 pictures and 5,560 questions. It also asks about front and behind, asks the second question again in other words, and asks which way the arrow points. The scenes are generated, so the right answers are exact and the same seed always gives the same test.

## Results

![Chart of three models. Probes read the side in the image and the direction of the arrow well above guessing, and the side from the arrow only a little above it. The models' own answers are lower, and on the side from the arrow they are at about 50%.](docs/readout.png)

The three models are SmolVLM in three sizes: about 256 million, 500 million and 2.2 billion weights. Orange is what a model says when asked directly. Blue is a linear probe, a simple program that is trained to read the same thing from the model's activations right before it answers the second question. The lines are 95% intervals.

| right answers | 256M | 500M | 2.2B |
|---|---:|---:|---:|
| side in the image | 56% | 57% | 54% |
| arrow points up or down | 51% | 80% | 73% |
| arrow points left or right | 51% | 55% | 61% |
| **side from the arrow** | **49%** | **50%** | **50%** |
| side from the arrow, read out by a probe | 57% | 61% | 61% |

The two rows about where the arrow points leave out unclear pictures. For example, up or down is not asked when the arrow points almost straight to the side (within 20 degrees). The other rows use all 768 pictures. The full tables are in [docs/results.md](docs/results.md).

I wrote down [what would count as an answer](docs/rules.md) before running the models on this test. After seeing the results of the two smaller models, but before those of the largest, I corrected two of the measures and added a control. All three changes are listed there too. This is my second version of the test. I ran the same models on the first one as well, but there the arrow alone gave most of the answers away.

- **No model takes the other person's view on left and right.** Asking in other words doesn't help (49 to 51% right).
- **On left and right, the middle model leans towards the picture.** It is right 60% of the time where the image and the arrow give the same answer, and 39% where they give opposite answers. A model that always goes by the picture would get 100% and 0%.
- **The models often go by the order of the two words.** Asked whether the arrow points left or right, the smallest model picks the word named first 98% of the time. Asked for the side from the arrow, the largest does so 95% of the time.
- **The pieces are inside.** Probes read out the side in the image (88 to 92%), whether the arrow points up or down (97 to 98%), and whether it points left or right (74 to 84%).
- **The side from the arrow leaves only a weak trace.** Probes reach 57 to 61%. With answers dealt out at random, the same probes get 48 to 52%, so it isn't luck. In the two larger models, this is more than can be worked out from their own answers. In the smallest, it is too close to say (57 against 54%).
- **In the smallest model, the trace was learned.** In a copy of it with random weights, probes still read out the side in the image (70%), but not where the arrow points or the side from the arrow (50 to 51%).
- **A little of the combining seems to happen inside the models.** A probe like this can't put the pieces together. When I give it the exact positions and directions, it scores 50%. The two pieces can be read out well, so combining them by hand would get further. But then it is not the model that combines them.
- **On front and behind, the answers are not much better, but the trace is stronger.** The two smaller models are no better than guessing (49 to 50%). The largest gets 53% right. By my rules, it is unclear whether it takes the other person's view here. Probes reach 63 to 76%. That may be because front and behind can be seen without taking anyone's view. What is in front is closer to the tip of the arrow than to its end.
- **When the square is above the arrow in the picture, the models lean more towards "behind".** This shows in the odds they give to the two words, for all three models and for both wordings of the question. But only the largest one also says "behind" more often (48% of the time, and 35% when the square is below the arrow). It fits how people describe photos, where things farther away are usually higher up. I only noticed this in the results, so it needs a test of its own.
- **The trace is there even when nobody asks for the view.** The probes do about as well when the question is only about the image.

## What this does not show

- The models also do badly on most of the easy questions. So I can't say that they see the arrow and then fail to use it.
- They are one family, [SmolVLM](https://huggingface.co/blog/smolvlm). This says nothing about vision-language models in general. The largest one also has a different image encoder, so this is not a clean test of size.
- The models had to answer in one word. I did not try letting them think step by step first.
- The pictures are flat maps with one kind of arrow, which always points within 35 degrees of up, down, left or right. Photos may give other results.
- Where the square is on the map nearly always gives away its side in the image. So a high score for the side in the image doesn't show that a model compared the square with the arrow. The place of the square alone says nothing about the side from the arrow.
- A probe shows what can be read out of the activations, not what the model uses. I tried an untrained copy of the smallest model only, so for the two larger ones I can't say that the trace was learned.

## Run it

Needs Python 3.10 or newer. On a MacBook with 16 GB of memory, the smallest model took about 36 minutes and the middle one about an hour. The largest took one to two hours, depending on the run. It is 4.5 GB, so close other programs first.

```bash
pip install -e ".[dev,probes,hf,docs]"

vpt generate --out data/balanced --n-scenes 192 --seed 1 --balanced
vpt eval --data data/balanced --model hf:HuggingFaceTB/SmolVLM-256M-Instruct \
    --out results/balanced/smolvlm-256m.json --activations activations/balanced/smolvlm-256m.npz
vpt analyze results/balanced/smolvlm-256m.json
vpt probe --data data/balanced --activations activations/balanced/smolvlm-256m.npz \
    --results results/balanced/smolvlm-256m.json --out results/balanced/smolvlm-256m-probes.json \
    --shuffles 40
```

`hf:` takes a model from the Hugging Face hub or a local folder. I have only run it with SmolVLM. Others should work if they load with `AutoModelForImageTextToText`, have a chat template, and mark the image with `<image>` in front of the question. Each picture goes through the model once, and all questions about it continue from there.

Fitting the probes takes two or three minutes per model. The control with random answers (`--shuffles 40`) takes 5 to 15 minutes more. You can leave it out for a first look.

`untrained:` in place of `hf:` takes the same network with random weights. These commands test the untrained copy:

```bash
vpt extract --data data/balanced --model untrained:HuggingFaceTB/SmolVLM-256M-Instruct \
    --out activations/balanced/smolvlm-256m-untrained.npz
vpt probe --data data/balanced --activations activations/balanced/smolvlm-256m-untrained.npz \
    --out results/balanced/smolvlm-256m-untrained-probes.json --shuffles 40
```

Three stand-ins check the scoring without a model: `random` guesses, `camera-frame` always answers from the image, and `oracle` always knows the answer.

The answers of all three models are in `results/balanced`. `python docs/make_results.py` turns them into the tables and charts, and `python docs/make_example.py` draws the example.

## Tests

```bash
ruff check . && ruff format --check .
pytest
```

They check that the arrow alone, the square alone, and the side in the image alone say nothing about the side from the arrow, that simple shortcuts score exactly 50%, that the probes find nothing in noise, and that reading a picture once gives the same answers as reading it again for each question. The tests that load a model build a tiny random one, so nothing is downloaded.

## Related work

- Leonard & Murray (2026), [Cognitively-Inspired Tokens Overcome Egocentric Bias in Multimodal Models](https://arxiv.org/abs/2601.16378). The closest to this project. It also separates the cases where the two views agree and differ, and looks for the direction someone faces inside a larger model.
- Prunty et al. (2026), [Visuospatial Perspective Taking in Multimodal Language Models](https://arxiv.org/abs/2603.23510). Asks four closed models about scenes seen from above, with an arrow.
- Kargin et al. (2026), [SpaRRTa](https://arxiv.org/abs/2601.11729). Probes image encoders for where things are, from the camera and from someone else's position.
- Gazak, Swindle & Fletcher (2026), [Sophon](https://arxiv.org/abs/2611.14838). Finds the same pattern on other spatial tasks: probes recover information from open models whose answers stay near chance.
- Wang et al. (2026), [Egocentric Bias in Vision-Language Models](https://arxiv.org/abs/2602.15892). Asks 103 models how turned text looks to someone else. They manage the parts of the task and fail when they have to combine them.
- Li et al. (2025), [ViewSpatial-Bench](https://arxiv.org/abs/2505.21500). Asks where things are from the camera's and from a person's viewpoint. Models do worse from the person's.
- Hegarty & Waller (2004), A dissociation between mental rotation and perspective-taking spatial abilities, *Intelligence*, 32(2), 175-191. The test for people that this one is loosely based on. They imagine standing at one object, facing a second, and point to a third.

## Next

- Change the pieces inside a model and see whether its answer follows.
- Models from other families.
- 3D scenes rendered in Unity in place of the flat map.

## License

MIT
