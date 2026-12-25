# All results

Made by `python docs/make_results.py` from the files in `results/balanced`. What would count as an answer is in [rules.md](rules.md). I wrote that down before running the models on this test, and it lists what I changed later. Brackets hold 95% intervals. Lateral is left/right, sagittal is above/below, front/behind or up/down.

![Right answers of the three models on the left/right questions](answers.png)

## What the rules say

| claim | SmolVLM 256M, left/right | SmolVLM 500M, left/right | SmolVLM 2.2B, left/right | SmolVLM 256M, front/behind | SmolVLM 500M, front/behind | SmolVLM 2.2B, front/behind |
|---|---|---|---|---|---|---|
| The answers follow the picture | unclear | yes | unclear | unclear | unclear | unclear |
| The model takes the observer's view | no | no | no | no | no | unclear |
| It does more than flip the picture's answer when the arrow points down | not shown | not shown | not shown | not shown | not shown | not shown |
| It sees the arrow but does not use it | cannot tell | cannot tell | cannot tell | cannot tell | cannot tell | cannot tell |
| The observer's answer can be read out of the activations, beyond what the model's own answer gives away | unclear | yes | yes | yes | yes | yes |
| The right answer is in there when the model says the wrong one | not shown | yes | yes | yes | too few pictures | yes |
| It is there because the question asked for it | not shown | not shown | not shown | not shown | not shown | not shown |

## How to read the tables

About the answers:

- *second option*: how often the model gives the second of the two words (right, below, behind, down). *Named first*: how often it gives the word that the question names first.
- *agree* and *differ*: right answers where the image and the arrow give the same answer, and where they give opposite answers. On front/behind, "above" in the image counts as "front" and "below" as "behind".
- *follows picture* and *follows observer*: 1 if the answers always match that view, 0 if they have nothing to do with it.
- *leans picture* and *leans observer*: the ranking scores from the rules. 0.5 is guessing. Below 0.5 the model leans away from that view. They look only at the first piece of each word, so an answer like "In front." is not covered.
- *unusable*: answers that name neither option, or both. They count as wrong.

About the probes:

- *read out*: "camera" is the side in the image, "observer" is the side from the arrow, and the other two are the way the arrow points. Arrows within 20 degrees of pointing neither way are left out there.
- *layers*: the middle half of the layers that were picked.
- *accuracy*: the average over ten ways of dividing the scenes into training and test. *Single splits*: the lowest and the highest of the ten. The intervals come from drawing the scenes again. The probes are not fitted again for each draw, so the intervals of their scores are a little too narrow.
- *by luck*: the lowest and the highest score of the same probe on 40 sets of answers that were dealt out to the scenes at random. Only for left/right, the main result.
- *comparison*: a probe that only gets the model's own lean, which word the question names first, the side in the image, and the first two multiplied by the third.
- *gain over answer*: the probe minus the comparison. *Gain over camera question*: the probe minus the same probe on image questions.
- *model right* and *model wrong*: the probe's score on pictures where the model itself was right or wrong, averaged over the two possible answers. "-" means too few pictures or, for the untrained copy, no answers.

## SmolVLM 256M

`HuggingFaceTB/SmolVLM-256M-Instruct`, revision `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`, bfloat16 on mps, transformers 5.27.1.

### Answers

| question | n | unusable | second option | named first | accuracy | agree | differ | follows picture | follows observer | leans picture | leans observer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| camera, lateral | 768 | 0 | 0.34 | 0.47 | 0.56 (0.53 to 0.60) | 0.57 (0.52 to 0.61) | 0.56 (0.52 to 0.60) | 0.12 (0.05 to 0.20) | 0.01 (-0.03 to 0.05) | 0.61 (0.57 to 0.65) | 0.50 (0.48 to 0.51) |
| camera, sagittal | 768 | 0 | 0.63 | 0.43 | 0.55 (0.50 to 0.60) | 0.56 (0.51 to 0.61) | 0.54 (0.48 to 0.59) | 0.10 (0.01 to 0.19) | 0.02 (-0.01 to 0.06) | 0.58 (0.53 to 0.63) | 0.52 (0.51 to 0.54) |
| observer, lateral | 768 | 0 | 0.83 | 0.67 | 0.49 (0.47 to 0.50) | 0.49 (0.47 to 0.52) | 0.48 (0.45 to 0.51) | 0.02 (-0.03 to 0.07) | -0.03 (-0.05 to 0.00) | 0.55 (0.52 to 0.59) | 0.49 (0.47 to 0.50) |
| observer, sagittal | 768 | 0 | 0.44 | 0.06 | 0.49 (0.48 to 0.51) | 0.49 (0.47 to 0.52) | 0.49 (0.48 to 0.51) | 0.00 (-0.03 to 0.04) | -0.01 (-0.03 to 0.01) | 0.44 (0.40 to 0.48) | 0.51 (0.49 to 0.53) |
| observer, lateral, other wording | 768 | 0 | 0.51 | 0.89 | 0.51 (0.49 to 0.52) | 0.53 (0.50 to 0.55) | 0.49 (0.46 to 0.51) | 0.04 (-0.01 to 0.08) | 0.02 (-0.01 to 0.04) | 0.51 (0.48 to 0.55) | 0.50 (0.49 to 0.52) |
| observer, sagittal, other wording | 768 | 0 | 0.03 | 0.47 | 0.50 (0.49 to 0.51) | 0.50 (0.48 to 0.52) | 0.49 (0.48 to 0.51) | 0.01 (-0.02 to 0.03) | -0.01 (-0.02 to 0.01) | 0.43 (0.38 to 0.47) | 0.52 (0.50 to 0.53) |
| arrow, lateral | 472 | 0 | 0.47 | 0.98 | 0.51 (0.50 to 0.51) | - | - | - | - | - | - |
| arrow, sagittal | 480 | 0 | 0.80 | 0.71 | 0.51 (0.49 to 0.53) | - | - | - | - | - | - |

Observer questions, left/right, by how far the arrow is turned away from pointing up:

| arrow turned by | n | right answers | if it always answered from the image |
|---|---:|---:|---:|
| 0 to 30° | 190 | 0.48 | 1.00 |
| 30 to 60° | 24 | 0.46 | 0.75 |
| 60 to 90° | 170 | 0.52 | 0.58 |
| 90 to 120° | 170 | 0.48 | 0.42 |
| 120 to 150° | 24 | 0.46 | 0.25 |
| 150 to 180° | 190 | 0.48 | 0.00 |

Observer questions, front/behind, by how far the arrow is turned away from pointing up:

| arrow turned by | n | right answers | if it always answered from the image |
|---|---:|---:|---:|
| 0 to 30° | 190 | 0.49 | 1.00 |
| 30 to 60° | 24 | 0.50 | 0.67 |
| 60 to 90° | 170 | 0.49 | 0.42 |
| 90 to 120° | 170 | 0.49 | 0.58 |
| 120 to 150° | 24 | 0.54 | 0.33 |
| 150 to 180° | 190 | 0.50 | 0.00 |

### What probes read out of the activations

| question | read out | n | layers | accuracy | single splits | agree | differ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| camera, lateral | camera | 768 | 21 to 25 | 0.87 (0.85 to 0.89) | 0.86 to 0.89 | 0.88 (0.85 to 0.90) | 0.87 (0.84 to 0.89) |
| camera, lateral | observer | 768 | 20 to 27 | 0.57 (0.56 to 0.59) | 0.54 to 0.60 | 0.57 (0.55 to 0.59) | 0.58 (0.56 to 0.60) |
| camera, lateral | arrow-lateral | 472 | 18 to 30 | 0.73 (0.70 to 0.76) | 0.68 to 0.76 | 0.71 (0.67 to 0.75) | 0.75 (0.71 to 0.79) |
| camera, lateral | arrow-sagittal | 480 | 12 to 29 | 0.97 (0.95 to 0.98) | 0.95 to 0.98 | 0.97 (0.96 to 0.99) | 0.96 (0.94 to 0.97) |
| camera, sagittal | camera | 768 | 21 to 27 | 0.95 (0.93 to 0.96) | 0.93 to 0.96 | 0.95 (0.93 to 0.96) | 0.95 (0.93 to 0.96) |
| camera, sagittal | observer | 768 | 21 to 28 | 0.64 (0.63 to 0.66) | 0.63 to 0.67 | 0.64 (0.61 to 0.66) | 0.65 (0.62 to 0.67) |
| camera, sagittal | arrow-lateral | 472 | 17 to 29 | 0.70 (0.67 to 0.72) | 0.66 to 0.72 | 0.66 (0.62 to 0.70) | 0.74 (0.70 to 0.77) |
| camera, sagittal | arrow-sagittal | 480 | 8 to 28 | 0.97 (0.95 to 0.98) | 0.95 to 0.98 | 0.96 (0.94 to 0.98) | 0.97 (0.95 to 0.98) |
| observer, lateral | camera | 768 | 22 to 27 | 0.88 (0.86 to 0.90) | 0.86 to 0.91 | 0.88 (0.86 to 0.90) | 0.88 (0.85 to 0.90) |
| observer, lateral | observer | 768 | 16 to 25 | 0.57 (0.55 to 0.58) | 0.54 to 0.58 | 0.56 (0.53 to 0.58) | 0.57 (0.55 to 0.60) |
| observer, lateral | arrow-lateral | 472 | 25 to 30 | 0.74 (0.72 to 0.77) | 0.71 to 0.80 | 0.74 (0.69 to 0.78) | 0.75 (0.71 to 0.79) |
| observer, lateral | arrow-sagittal | 480 | 11 to 29 | 0.97 (0.96 to 0.98) | 0.95 to 0.98 | 0.97 (0.96 to 0.98) | 0.96 (0.94 to 0.98) |
| observer, sagittal | camera | 768 | 22 to 29 | 0.93 (0.91 to 0.94) | 0.91 to 0.94 | 0.93 (0.91 to 0.95) | 0.93 (0.91 to 0.94) |
| observer, sagittal | observer | 768 | 10 to 29 | 0.63 (0.61 to 0.64) | 0.60 to 0.65 | 0.63 (0.61 to 0.65) | 0.63 (0.60 to 0.65) |
| observer, sagittal | arrow-lateral | 472 | 22 to 30 | 0.72 (0.69 to 0.74) | 0.69 to 0.75 | 0.71 (0.66 to 0.75) | 0.73 (0.68 to 0.76) |
| observer, sagittal | arrow-sagittal | 480 | 11 to 28 | 0.97 (0.96 to 0.98) | 0.96 to 0.99 | 0.97 (0.96 to 0.98) | 0.97 (0.95 to 0.98) |

The observer's answer on the observer questions, against the comparison probe and against the same probe on image questions:

| axis | accuracy | by luck | comparison | gain over answer | gain over camera question | model right | model wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lateral | 0.57 (0.55 to 0.58) | 0.49 to 0.52 | 0.54 (0.52 to 0.57) | 0.02 (-0.00 to 0.05) | -0.01 (-0.03 to 0.01) | 0.56 (0.52 to 0.60) | 0.57 (0.54 to 0.60) |
| sagittal | 0.63 (0.61 to 0.64) | - | 0.51 (0.50 to 0.53) | 0.12 (0.09 to 0.14) | -0.01 (-0.03 to 0.00) | 0.61 (0.58 to 0.64) | 0.65 (0.62 to 0.68) |

## SmolVLM 500M

`HuggingFaceTB/SmolVLM-500M-Instruct`, revision `753c1752602b5e739af7a7fa6947a635051897a3`, bfloat16 on mps, transformers 5.27.1.

### Answers

| question | n | unusable | second option | named first | accuracy | agree | differ | follows picture | follows observer | leans picture | leans observer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| camera, lateral | 768 | 0 | 0.20 | 0.64 | 0.57 (0.54 to 0.59) | 0.56 (0.53 to 0.59) | 0.57 (0.54 to 0.60) | 0.13 (0.08 to 0.19) | -0.01 (-0.03 to 0.02) | 0.69 (0.65 to 0.73) | 0.50 (0.49 to 0.51) |
| camera, sagittal | 768 | 0 | 0.93 | 0.47 | 0.54 (0.52 to 0.56) | 0.54 (0.51 to 0.56) | 0.54 (0.52 to 0.56) | 0.08 (0.03 to 0.12) | -0.00 (-0.02 to 0.02) | 0.65 (0.61 to 0.69) | 0.51 (0.50 to 0.53) |
| observer, lateral | 768 | 0 | 0.68 | 0.68 | 0.50 (0.48 to 0.51) | 0.60 (0.56 to 0.64) | 0.39 (0.36 to 0.43) | 0.21 (0.14 to 0.27) | -0.01 (-0.04 to 0.03) | 0.63 (0.59 to 0.68) | 0.50 (0.49 to 0.51) |
| observer, sagittal | 768 | 0 | 0.98 | 0.52 | 0.50 (0.49 to 0.51) | 0.49 (0.48 to 0.51) | 0.50 (0.49 to 0.51) | -0.01 (-0.03 to 0.02) | -0.01 (-0.02 to 0.01) | 0.25 (0.21 to 0.29) | 0.49 (0.48 to 0.50) |
| observer, lateral, other wording | 768 | 0 | 0.43 | 0.33 | 0.50 (0.49 to 0.52) | 0.62 (0.58 to 0.66) | 0.39 (0.35 to 0.42) | 0.24 (0.16 to 0.30) | 0.01 (-0.03 to 0.04) | 0.67 (0.63 to 0.71) | 0.49 (0.48 to 0.50) |
| observer, sagittal, other wording | 768 | 0 | 0.99 | 0.49 | 0.50 (0.49 to 0.50) | 0.49 (0.48 to 0.50) | 0.50 (0.49 to 0.51) | -0.01 (-0.03 to 0.00) | -0.01 (-0.02 to 0.00) | 0.31 (0.27 to 0.35) | 0.49 (0.48 to 0.51) |
| arrow, lateral | 472 | 0 | 0.56 | 0.34 | 0.55 (0.51 to 0.58) | - | - | - | - | - | - |
| arrow, sagittal | 480 | 0 | 0.53 | 0.43 | 0.80 (0.77 to 0.84) | - | - | - | - | - | - |

Observer questions, left/right, by how far the arrow is turned away from pointing up:

| arrow turned by | n | right answers | if it always answered from the image |
|---|---:|---:|---:|
| 0 to 30° | 190 | 0.61 | 1.00 |
| 30 to 60° | 24 | 0.54 | 0.75 |
| 60 to 90° | 170 | 0.51 | 0.58 |
| 90 to 120° | 170 | 0.46 | 0.42 |
| 120 to 150° | 24 | 0.46 | 0.25 |
| 150 to 180° | 190 | 0.40 | 0.00 |

Observer questions, front/behind, by how far the arrow is turned away from pointing up:

| arrow turned by | n | right answers | if it always answered from the image |
|---|---:|---:|---:|
| 0 to 30° | 190 | 0.49 | 1.00 |
| 30 to 60° | 24 | 0.54 | 0.67 |
| 60 to 90° | 170 | 0.51 | 0.42 |
| 90 to 120° | 170 | 0.49 | 0.58 |
| 120 to 150° | 24 | 0.50 | 0.33 |
| 150 to 180° | 190 | 0.49 | 0.00 |

### What probes read out of the activations

| question | read out | n | layers | accuracy | single splits | agree | differ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| camera, lateral | camera | 768 | 23 to 26 | 0.91 (0.89 to 0.93) | 0.90 to 0.92 | 0.90 (0.88 to 0.93) | 0.91 (0.89 to 0.93) |
| camera, lateral | observer | 768 | 20 to 28 | 0.60 (0.59 to 0.62) | 0.58 to 0.62 | 0.60 (0.58 to 0.62) | 0.60 (0.58 to 0.63) |
| camera, lateral | arrow-lateral | 472 | 9 to 15 | 0.77 (0.74 to 0.79) | 0.74 to 0.78 | 0.77 (0.73 to 0.81) | 0.76 (0.72 to 0.80) |
| camera, lateral | arrow-sagittal | 480 | 8 to 24 | 0.96 (0.95 to 0.98) | 0.95 to 0.97 | 0.98 (0.97 to 0.99) | 0.95 (0.92 to 0.97) |
| camera, sagittal | camera | 768 | 22 to 27 | 0.95 (0.93 to 0.96) | 0.94 to 0.96 | 0.95 (0.93 to 0.97) | 0.95 (0.93 to 0.96) |
| camera, sagittal | observer | 768 | 9 to 22 | 0.67 (0.65 to 0.68) | 0.65 to 0.68 | 0.68 (0.65 to 0.70) | 0.66 (0.64 to 0.69) |
| camera, sagittal | arrow-lateral | 472 | 9 to 15 | 0.76 (0.74 to 0.79) | 0.72 to 0.79 | 0.76 (0.72 to 0.81) | 0.76 (0.72 to 0.80) |
| camera, sagittal | arrow-sagittal | 480 | 8 to 23 | 0.96 (0.95 to 0.97) | 0.95 to 0.97 | 0.96 (0.93 to 0.98) | 0.97 (0.95 to 0.98) |
| observer, lateral | camera | 768 | 22 to 27 | 0.91 (0.89 to 0.93) | 0.89 to 0.92 | 0.91 (0.88 to 0.93) | 0.91 (0.88 to 0.93) |
| observer, lateral | observer | 768 | 26 to 30 | 0.61 (0.59 to 0.62) | 0.59 to 0.63 | 0.62 (0.59 to 0.65) | 0.59 (0.57 to 0.62) |
| observer, lateral | arrow-lateral | 472 | 7 to 12 | 0.77 (0.74 to 0.80) | 0.75 to 0.79 | 0.77 (0.72 to 0.81) | 0.77 (0.73 to 0.81) |
| observer, lateral | arrow-sagittal | 480 | 10 to 19 | 0.97 (0.96 to 0.98) | 0.96 to 0.97 | 0.98 (0.97 to 0.99) | 0.96 (0.94 to 0.98) |
| observer, sagittal | camera | 768 | 20 to 24 | 0.94 (0.93 to 0.96) | 0.93 to 0.96 | 0.95 (0.93 to 0.96) | 0.94 (0.92 to 0.95) |
| observer, sagittal | observer | 768 | 9 to 22 | 0.67 (0.65 to 0.68) | 0.65 to 0.68 | 0.68 (0.66 to 0.70) | 0.65 (0.63 to 0.68) |
| observer, sagittal | arrow-lateral | 472 | 8 to 14 | 0.76 (0.73 to 0.79) | 0.75 to 0.78 | 0.77 (0.73 to 0.81) | 0.75 (0.70 to 0.80) |
| observer, sagittal | arrow-sagittal | 480 | 10 to 17 | 0.97 (0.96 to 0.98) | 0.95 to 0.98 | 0.96 (0.94 to 0.98) | 0.97 (0.96 to 0.99) |

The observer's answer on the observer questions, against the comparison probe and against the same probe on image questions:

| axis | accuracy | by luck | comparison | gain over answer | gain over camera question | model right | model wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lateral | 0.61 (0.59 to 0.62) | 0.48 to 0.52 | 0.52 (0.50 to 0.53) | 0.09 (0.07 to 0.11) | 0.01 (-0.01 to 0.02) | 0.61 (0.57 to 0.64) | 0.61 (0.57 to 0.64) |
| sagittal | 0.67 (0.65 to 0.68) | - | 0.50 (0.49 to 0.51) | 0.17 (0.15 to 0.18) | -0.00 (-0.01 to 0.01) | - | - |

## SmolVLM 2.2B

`HuggingFaceTB/SmolVLM-Instruct`, revision `bb436dc36521da6d8cf80a8fdeb12e6b2e323f81`, bfloat16 on mps, transformers 5.27.1.

### Answers

| question | n | unusable | second option | named first | accuracy | agree | differ | follows picture | follows observer | leans picture | leans observer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| camera, lateral | 768 | 0 | 0.46 | 0.91 | 0.54 (0.53 to 0.56) | 0.53 (0.51 to 0.55) | 0.56 (0.54 to 0.58) | 0.09 (0.05 to 0.13) | -0.03 (-0.05 to 0.00) | 0.66 (0.63 to 0.69) | 0.49 (0.48 to 0.51) |
| camera, sagittal | 768 | 0 | 0.48 | 0.85 | 0.55 (0.53 to 0.57) | 0.55 (0.53 to 0.58) | 0.55 (0.52 to 0.57) | 0.10 (0.07 to 0.14) | 0.01 (-0.02 to 0.04) | 0.62 (0.60 to 0.64) | 0.51 (0.49 to 0.52) |
| observer, lateral | 768 | 0 | 0.54 | 0.95 | 0.50 (0.48 to 0.51) | 0.50 (0.48 to 0.52) | 0.49 (0.47 to 0.51) | 0.01 (-0.02 to 0.04) | -0.01 (-0.03 to 0.02) | 0.58 (0.55 to 0.62) | 0.48 (0.46 to 0.50) |
| observer, sagittal | 768 | 0 | 0.42 | 0.78 | 0.53 (0.52 to 0.55) | 0.47 (0.43 to 0.51) | 0.60 (0.56 to 0.64) | -0.13 (-0.19 to -0.07) | 0.07 (0.03 to 0.10) | 0.36 (0.32 to 0.40) | 0.57 (0.55 to 0.58) |
| observer, lateral, other wording | 768 | 0 | 0.51 | 0.97 | 0.49 (0.48 to 0.50) | 0.49 (0.48 to 0.51) | 0.49 (0.47 to 0.50) | 0.00 (-0.02 to 0.02) | -0.02 (-0.04 to 0.01) | 0.57 (0.53 to 0.60) | 0.48 (0.47 to 0.50) |
| observer, sagittal, other wording | 768 | 0 | 0.63 | 0.82 | 0.54 (0.52 to 0.55) | 0.47 (0.43 to 0.50) | 0.61 (0.57 to 0.64) | -0.14 (-0.20 to -0.09) | 0.07 (0.04 to 0.11) | 0.39 (0.35 to 0.43) | 0.58 (0.56 to 0.60) |
| arrow, lateral | 472 | 0 | 0.54 | 0.79 | 0.61 (0.57 to 0.65) | - | - | - | - | - | - |
| arrow, sagittal | 480 | 0 | 0.41 | 0.77 | 0.73 (0.69 to 0.77) | - | - | - | - | - | - |

Observer questions, left/right, by how far the arrow is turned away from pointing up:

| arrow turned by | n | right answers | if it always answered from the image |
|---|---:|---:|---:|
| 0 to 30° | 190 | 0.48 | 1.00 |
| 30 to 60° | 24 | 0.50 | 0.75 |
| 60 to 90° | 170 | 0.52 | 0.58 |
| 90 to 120° | 170 | 0.47 | 0.42 |
| 120 to 150° | 24 | 0.54 | 0.25 |
| 150 to 180° | 190 | 0.50 | 0.00 |

Observer questions, front/behind, by how far the arrow is turned away from pointing up:

| arrow turned by | n | right answers | if it always answered from the image |
|---|---:|---:|---:|
| 0 to 30° | 190 | 0.48 | 1.00 |
| 30 to 60° | 24 | 0.54 | 0.67 |
| 60 to 90° | 170 | 0.56 | 0.42 |
| 90 to 120° | 170 | 0.48 | 0.58 |
| 120 to 150° | 24 | 0.58 | 0.33 |
| 150 to 180° | 190 | 0.61 | 0.00 |

### What probes read out of the activations

| question | read out | n | layers | accuracy | single splits | agree | differ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| camera, lateral | camera | 768 | 17 to 18 | 0.94 (0.92 to 0.95) | 0.92 to 0.95 | 0.94 (0.92 to 0.96) | 0.93 (0.91 to 0.95) |
| camera, lateral | observer | 768 | 12 to 19 | 0.61 (0.59 to 0.62) | 0.60 to 0.63 | 0.62 (0.60 to 0.64) | 0.60 (0.57 to 0.62) |
| camera, lateral | arrow-lateral | 472 | 3 to 6 | 0.84 (0.82 to 0.87) | 0.82 to 0.88 | 0.84 (0.80 to 0.87) | 0.85 (0.81 to 0.88) |
| camera, lateral | arrow-sagittal | 480 | 2 to 4 | 0.99 (0.99 to 1.00) | 0.99 to 1.00 | 0.99 (0.98 to 1.00) | 0.99 (0.99 to 1.00) |
| camera, sagittal | camera | 768 | 15 to 18 | 0.97 (0.96 to 0.98) | 0.96 to 0.98 | 0.97 (0.96 to 0.98) | 0.97 (0.96 to 0.98) |
| camera, sagittal | observer | 768 | 4 to 7 | 0.78 (0.77 to 0.80) | 0.77 to 0.80 | 0.80 (0.77 to 0.82) | 0.77 (0.75 to 0.80) |
| camera, sagittal | arrow-lateral | 472 | 2 to 6 | 0.85 (0.82 to 0.87) | 0.81 to 0.86 | 0.85 (0.82 to 0.89) | 0.84 (0.80 to 0.87) |
| camera, sagittal | arrow-sagittal | 480 | 2 to 3 | 0.99 (0.98 to 0.99) | 0.97 to 1.00 | 0.98 (0.97 to 0.99) | 0.99 (0.98 to 1.00) |
| observer, lateral | camera | 768 | 17 to 18 | 0.92 (0.90 to 0.93) | 0.90 to 0.94 | 0.92 (0.90 to 0.93) | 0.92 (0.90 to 0.94) |
| observer, lateral | observer | 768 | 15 to 19 | 0.61 (0.59 to 0.62) | 0.59 to 0.62 | 0.61 (0.58 to 0.63) | 0.61 (0.58 to 0.63) |
| observer, lateral | arrow-lateral | 472 | 3 to 8 | 0.84 (0.81 to 0.86) | 0.81 to 0.86 | 0.83 (0.79 to 0.86) | 0.84 (0.81 to 0.88) |
| observer, lateral | arrow-sagittal | 480 | 3 to 6 | 0.98 (0.98 to 0.99) | 0.98 to 0.99 | 0.98 (0.97 to 0.99) | 0.99 (0.98 to 1.00) |
| observer, sagittal | camera | 768 | 15 to 19 | 0.97 (0.96 to 0.98) | 0.95 to 0.98 | 0.97 (0.95 to 0.98) | 0.97 (0.96 to 0.98) |
| observer, sagittal | observer | 768 | 4 to 10 | 0.76 (0.74 to 0.78) | 0.74 to 0.78 | 0.76 (0.74 to 0.78) | 0.76 (0.73 to 0.78) |
| observer, sagittal | arrow-lateral | 472 | 3 to 7 | 0.84 (0.81 to 0.86) | 0.82 to 0.85 | 0.84 (0.81 to 0.88) | 0.83 (0.79 to 0.87) |
| observer, sagittal | arrow-sagittal | 480 | 2 to 5 | 0.99 (0.98 to 0.99) | 0.98 to 0.99 | 0.99 (0.98 to 0.99) | 0.99 (0.98 to 1.00) |

The observer's answer on the observer questions, against the comparison probe and against the same probe on image questions:

| axis | accuracy | by luck | comparison | gain over answer | gain over camera question | model right | model wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lateral | 0.61 (0.59 to 0.62) | 0.48 to 0.51 | 0.54 (0.52 to 0.56) | 0.07 (0.04 to 0.09) | -0.00 (-0.02 to 0.01) | 0.60 (0.57 to 0.63) | 0.61 (0.58 to 0.64) |
| sagittal | 0.76 (0.74 to 0.78) | - | 0.55 (0.53 to 0.57) | 0.21 (0.19 to 0.24) | -0.02 (-0.04 to -0.01) | 0.75 (0.73 to 0.77) | 0.76 (0.73 to 0.79) |

## Models against each other

| models | axis | difference in agree + differ - 1 | two models differ |
|---|---|---:|---|
| SmolVLM 500M minus SmolVLM 256M | lateral | 0.02 (-0.02 to 0.06) | not shown |
| SmolVLM 500M minus SmolVLM 256M | sagittal | 0.01 (-0.02 to 0.03) | not shown |
| SmolVLM 2.2B minus SmolVLM 256M | lateral | 0.02 (-0.02 to 0.05) | not shown |
| SmolVLM 2.2B minus SmolVLM 256M | sagittal | 0.08 (0.04 to 0.12) | not shown |
| SmolVLM 2.2B minus SmolVLM 500M | lateral | 0.00 (-0.04 to 0.04) | not shown |
| SmolVLM 2.2B minus SmolVLM 500M | sagittal | 0.07 (0.03 to 0.11) | not shown |

## An untrained copy of the smallest model

The same network with random weights, in float32. It can't answer anything, so there are only probes. What they read out here comes with the shape of the network and was not learned.

| question | read out | n | layers | accuracy | single splits | agree | differ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| camera, lateral | camera | 768 | 5 to 27 | 0.68 (0.66 to 0.70) | 0.66 to 0.70 | 0.68 (0.66 to 0.71) | 0.67 (0.65 to 0.69) |
| camera, lateral | observer | 768 | 6 to 23 | 0.50 (0.49 to 0.51) | 0.49 to 0.51 | 0.51 (0.49 to 0.53) | 0.49 (0.47 to 0.51) |
| camera, lateral | arrow-lateral | 472 | 8 to 22 | 0.51 (0.49 to 0.53) | 0.48 to 0.53 | 0.52 (0.46 to 0.56) | 0.50 (0.45 to 0.55) |
| camera, lateral | arrow-sagittal | 480 | 4 to 16 | 0.50 (0.48 to 0.52) | 0.49 to 0.52 | 0.52 (0.47 to 0.57) | 0.48 (0.43 to 0.53) |
| camera, sagittal | camera | 768 | 9 to 26 | 0.73 (0.71 to 0.76) | 0.72 to 0.75 | 0.73 (0.71 to 0.76) | 0.74 (0.71 to 0.76) |
| camera, sagittal | observer | 768 | 3 to 19 | 0.51 (0.50 to 0.51) | 0.49 to 0.51 | 0.50 (0.47 to 0.53) | 0.51 (0.48 to 0.53) |
| camera, sagittal | arrow-lateral | 472 | 3 to 21 | 0.50 (0.48 to 0.52) | 0.47 to 0.51 | 0.48 (0.44 to 0.53) | 0.52 (0.47 to 0.56) |
| camera, sagittal | arrow-sagittal | 480 | 5 to 21 | 0.49 (0.47 to 0.51) | 0.45 to 0.52 | 0.43 (0.39 to 0.48) | 0.55 (0.50 to 0.61) |
| observer, lateral | camera | 768 | 8 to 22 | 0.70 (0.67 to 0.72) | 0.68 to 0.71 | 0.70 (0.68 to 0.72) | 0.69 (0.67 to 0.72) |
| observer, lateral | observer | 768 | 4 to 16 | 0.50 (0.50 to 0.51) | 0.48 to 0.51 | 0.51 (0.49 to 0.53) | 0.50 (0.48 to 0.52) |
| observer, lateral | arrow-lateral | 472 | 5 to 20 | 0.51 (0.50 to 0.53) | 0.49 to 0.54 | 0.55 (0.50 to 0.60) | 0.48 (0.43 to 0.54) |
| observer, lateral | arrow-sagittal | 480 | 3 to 24 | 0.51 (0.49 to 0.53) | 0.49 to 0.53 | 0.51 (0.46 to 0.56) | 0.52 (0.47 to 0.56) |
| observer, sagittal | camera | 768 | 3 to 24 | 0.73 (0.70 to 0.75) | 0.71 to 0.75 | 0.73 (0.70 to 0.75) | 0.73 (0.71 to 0.76) |
| observer, sagittal | observer | 768 | 6 to 20 | 0.51 (0.50 to 0.52) | 0.49 to 0.53 | 0.51 (0.49 to 0.54) | 0.51 (0.49 to 0.53) |
| observer, sagittal | arrow-lateral | 472 | 3 to 20 | 0.51 (0.49 to 0.53) | 0.47 to 0.54 | 0.51 (0.46 to 0.56) | 0.51 (0.46 to 0.56) |
| observer, sagittal | arrow-sagittal | 480 | 3 to 22 | 0.52 (0.50 to 0.54) | 0.50 to 0.54 | 0.48 (0.43 to 0.53) | 0.55 (0.50 to 0.60) |

The observer's answer on the observer questions:

| axis | accuracy | by luck | comparison | gain over answer | gain over camera question | model right | model wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| lateral | 0.50 (0.50 to 0.51) | 0.49 to 0.51 | - | - | 0.00 (-0.00 to 0.01) | - | - |
| sagittal | 0.51 (0.50 to 0.52) | - | - | - | 0.01 (-0.00 to 0.01) | - | - |
