# What would count as an answer

I wrote these rules before running any model on this test. I had already run the three models on an earlier version of it, in which the arrow alone gave most of the answers away. The limits are the ones I used there, except that the third line went from 75% to 80%, and that on the fifth line the left/right probe now also has to beat the probes fitted to random answers.

Every interval is a 95% interval from drawing the 192 scenes again 2,000 times, always keeping the four versions of a scene together. Left/right is the main result. Front/behind comes second and follows the same rules.

"Agree" is the accuracy on pictures where the image and the observer's view give the same answer, "differ" the accuracy where they give opposite answers.

| claim | yes, if | no, if |
|---|---|---|
| The answers follow the picture | agree - differ is at least 0.20, interval above 0 | the whole interval is between -0.10 and 0.10, and that of the ranking score for the picture's answer between 0.45 and 0.55 |
| The model takes the observer's view | agree + differ - 1 is at least 0.20, and differ is above 50% with its whole interval | the interval ends below 0.10, and that of the ranking score for the observer's answer below 0.55 |
| It does more than flip the picture's answer when the arrow points down | accuracy on all pictures is above 80% with its whole interval | |
| It sees the arrow but does not use it | both arrow questions and the matching question about the image are at least 80% right with intervals above 70%, while agree + differ - 1 ends below 0.10 | |
| The observer's answer can be read out of the activations, beyond what the model's own answer gives away | the probe beats the comparison probe by at least 5 points with its interval above 0, and is above 50% on both agree and differ. For left/right it also beats all 40 probes that were fitted to random answers | the gain ends below 5 points |
| The right answer is in there when the model says the wrong one | the line above holds, and the probe is above 50% with its interval both where the model was right and where it was wrong | |
| It is there because the question asked for it | the probe on observer questions beats the same probe on image questions by at least 5 points, interval above 0 | |
| Two models differ | the interval of the difference in agree + differ - 1 leaves out 0, and the difference is at least 0.10 | |

Anything in between is "unclear". On a line without a "no", anything short of "yes" is "not shown".

- The ranking score is the chance that the model leans more towards "right" when the answer is "right" than when it is "left". 0.5 is guessing. It is worked out for each order of the two words and averaged, so neither a preference for one word nor one for the word named first affects it. There is one for the observer's answer and one for the picture's.
- If one of the three questions behind "sees the arrow" has an interval that reaches 60% or lower, the verdict is "cannot tell".
- Every probe score is the average over ten ways of dividing the scenes into training and test. A single one can be off by several points. The probes are not fitted again for each draw of the scenes, so the intervals of their scores are a little too narrow.
- The comparison probe only gets the model's own lean, which word the question names first, the target's side in the image, and the first two multiplied by the third.
- For the random answers, the right answers are dealt out to the scenes anew. There is then nothing to find.
- "Too few pictures" means that the model was right, or wrong, on fewer than 40 pictures with one of the two answers. I do not split the results further then.
- The three models are three models, not a size trend.

## Changed later

The first came after the results of the smallest model, the other two after those of the two smaller ones, and all three before those of the largest. The rules above already include the last two.

- **An untrained copy.** The same probes also run on a copy of the smallest model with random weights. The trace of the observer's answer counts as learned if the trained model's probe scores higher and the two intervals don't overlap. I wrote this down before I ran it.
- **The word order in the comparison probe.** At first it did not know which word the question names first. That order moves the smallest model's lean so much that it hid what else is in the lean. For left/right, "can be read out" went from "yes" to "unclear" for that model, and "the right answer is in there" from "yes" to "not shown".
- **The word order in the ranking score.** At first all questions went into one ranking, and the order of the words pulled the smallest model's score towards 0.5. "The answers follow the picture" went from "no" to "unclear" for that model, on left/right and on front/behind.

No verdict on the middle model changed.
