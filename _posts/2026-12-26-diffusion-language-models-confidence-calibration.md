---
layout: post
title: "Diffusion Language Models: When Should We Trust a Token?"
date: 2026-12-26
description: "A simple guide to masked diffusion, confidence calibration, and the trade-off between fast generation and careful revision."
tags: [diffusion, language-models, calibration, uncertainty, efficient-inference]
math: true
---

> A language model can sound certain and still be wrong. A diffusion language model
> adds another question: **is this prediction ready to become part of the answer,
> or should we wait?**

Most language models write from left to right. They choose a token, add it to the
text, and then choose the next one. Diffusion language models offer a different
route: start with missing or noisy text and recover it over several rounds.

This opens the door to filling several gaps at once. But it also creates a tricky
decision. If the model gives one possible token a probability of 0.95, should we
reveal it immediately? Does that number mean the token has a 95% chance of being
correct? And what happens if the model changes its mind after seeing more context?

These are related questions, but they are **not the same question**.

This post focuses on **masked diffusion language models**, where noise means
replacing tokens with a special `[MASK]` symbol. Not every text diffusion model
works this way: some use continuous, noisy embeddings instead. The masking version
is the setting for the decoding and calibration papers discussed below.

## 1. From writing the next word to filling the gaps

An autoregressive model learns to predict a token from the text before it:

```text
The -> The capital -> The capital of -> ...
```

A masked diffusion model learns to recover missing tokens from whatever context
is visible. During training, we take real text, mask different amounts of it, and
ask the model to predict the missing pieces:

```text
Original:       The capital of France is Paris.
Partly masked:  The [MASK] of France is [MASK].
Mostly masked:  [MASK] [MASK] of [MASK] [MASK] [MASK].
```

These are word-level illustrations; real models use tokenizer pieces.

During generation, the prompt stays visible and the answer usually starts as a
sequence of masks. A decoder gradually fills those positions. It can use visible
text on **both sides** of a gap, not just on the left.

There are two parts to this system:

- **The model** predicts a distribution over possible tokens at each position.
- **The decoder** decides which positions to reveal, how many to reveal together,
  and whether an earlier choice can be revised.

This distinction matters. The same model weights can behave differently under
different decoding rules.

The foundations are now well established. **SEDD**, at ICML 2024, developed a
score-based approach to discrete diffusion.[^sedd] **MDLM**, at NeurIPS 2024,
simplified masked diffusion training into a weighted combination of familiar
masked-token prediction losses.[^mdlm] **LLaDA**, at NeurIPS 2025, demonstrated
pretraining and instruction tuning at the 8-billion-parameter scale.[^llada]

None of these results means that diffusion automatically makes generation faster,
or that its confidence scores are automatically calibrated.

### A surprising limitation: not all diffusion decoders revise

"Diffusion" may suggest repeatedly fixing an entire draft. But in the basic
absorbing-state sampler used by MDLM, an unmasked token is carried forward
unchanged. Once revealed, it stays revealed.[^mdlm]

So there can be many denoising rounds without any chance to repair a particular
committed token. Revision requires an additional mechanism, such as **remasking**.

## 2. Confidence is a number. Calibration is a promise about that number

At a masked position, the model produces probabilities over its vocabulary.
A common confidence score is the probability of its most likely token:

$$
c_i^{(k)} = \max_v p_\theta(v \mid x^{(k)}, \text{prompt}).
$$

Here, i is a position, k is a decoding round, and x(k) is the current
partially filled answer.

If the largest probability is 0.95, we call that prediction "95% confident."
That is a description of the model's output, **not yet evidence of 95% accuracy**.

A calibrated model should be correct about 80% of the time among predictions
assigned confidence near 0.80. This is a statement about a group of predictions,
not a guarantee for one prediction.

For a made-up example, suppose we collect 100 predictions with confidence near
0.90:

- If about 90 are correct, the confidence is well calibrated in that group.
- If only 60 are correct, the model is overconfident.
- If 98 are correct, the model is underconfident.

Guo and colleagues made this distinction central in their ICML 2017 study of
modern neural networks.[^guo] A model can become more accurate while its confidence
becomes less trustworthy.

![Confidence histograms and reliability diagrams comparing LeNet and ResNet on CIFAR-100. ResNet is more accurate but has a larger confidence-accuracy gap.]({{ '/assets/img/posts/diffusion-confidence/guo-2017-figure-1.png' | relative_url }}){: style="display: block; width: 100%; max-width: 560px; height: auto; margin: 1rem auto; background: white;" }

*Figure 1. Reproduced from Figure 1 of Guo, Pleiss, Sun, and Weinberger,
["On Calibration of Modern Neural Networks"](https://proceedings.mlr.press/v70/guo17a.html),
ICML 2017. The top plots show where confidence scores fall. In the bottom plots,
blue bars near the diagonal indicate better calibration; the red gaps show
overconfidence. These are image-classification results, not diffusion-LM results.
The figure is cropped from the PDF, without changing its plots.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

### Three different meanings of "trust this token"

For diffusion models, it helps to separate three goals:

| Goal | Question |
| --- | --- |
| Token calibration | Does a confidence of 0.90 correspond to about 90% correctness under a specified token-level test? |
| Decoding readiness | Is this token stable enough to reveal now, given that other positions are still missing? |
| Answer reliability | Is the completed answer correct, useful, or factually supported? |

A score can be useful for choosing the next position without being a calibrated
probability. And even well-calibrated token predictions do not directly give us
the probability that a whole answer is correct.

In open-ended text, "correct token" also needs a definition. A reference may say
"quick" while a valid answer says "fast." Exact token matching is useful for
reconstructing masked reference text, but it is not a complete test of meaning
or factual correctness.

## 3. Why confidence is especially tricky during diffusion

### The evidence changes every round

Early predictions are made with many gaps in the answer. Later predictions have
more context. A token can look likely before the model has worked out the
reasoning that should justify it.

The changing context means that early and late predictions need not have the same
calibration. A useful evaluation should check them separately, rather than relying
only on one average over the whole decoding process.

CadLLM, published in **Findings of ACL 2026**, studies how confidence varies across
generation blocks and decoding steps.[^cadllm] Its plots show that confidence
typically rises within a block, but different blocks have different profiles.

![CadLLM heatmaps of mean confidence across decoding steps and generation blocks for GSM8K, HumanEval, and MBPP.]({{ '/assets/img/posts/diffusion-confidence/cadllm-2026-figure-1a.png' | relative_url }}){: style="display: block; width: 100%; height: auto; margin: 1rem auto; background: white;" }

*Figure 2. Panel (a) of Figure 1 from Shen and colleagues,
["Improving the Throughput of Diffusion-based Large Language Models via a Training-Free Confidence-Aware Calibration"](https://aclanthology.org/2026.findings-acl.478/),
Findings of ACL 2026. Horizontal position is the step index; vertical position is
the block index. Brighter regions have higher mean confidence. This shows
variation in confidence, not whether those probabilities match correctness.
Cropped to panel (a); the plots are unchanged.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

### Revealing several tokens can break their dependencies

Consider a toy example where two completions are valid:

```text
She walks.
They walk.
```

If two masked positions are sampled independently from their individual
distributions, the decoder might produce:

```text
She walk.
```

Each choice could make sense on its own, yet the pair does not agree.

The issue is that

$$
p(a,b \mid \text{context})
\neq
p(a \mid \text{context})\,p(b \mid \text{context})
$$

in general. Predicting both tokens in one network pass does not mean that
independent sampling captures their joint relationship.

**Adaptive Parallel Decoding**, at NeurIPS 2025, analyzes this speed-quality
problem.[^apd] It is not purely a calibration problem: even accurate individual
probabilities can lose dependencies when sampled independently.

### A wrong choice becomes part of the next round's evidence

Once revealed, a token affects predictions at other positions. A premature answer
digit can influence the surrounding explanation. That creates a feedback loop:
the model is now reasoning in a context that contains its own earlier choice.

DecoCal, at ACL 2026, presents a GSM8K case study where plain confidence
thresholding commits answer digits before a valid calculation is formed; its
history-aware decoder waits longer and obtains the correct answer.[^decocal]

That example illustrates a failure mode. It is not proof that every early answer
token is wrong, or that every diffusion model behaves this way.

### Repetition is not independent evidence

A prediction that appears in several consecutive rounds may be stable.
But those rounds share the same model and much of the same context. They are
not independent votes from different experts.

Repeated agreement can help a decoder avoid a temporary spike in confidence.
It cannot, by itself, turn an incorrect belief into a correct one.

## 4. What solutions have people proposed?

The proposals below act at different levels. Some change probability estimates;
others change how the decoder uses those estimates.

### A. Calibrate the probabilities on held-out data

A simple starting point is **temperature scaling**, studied by Guo and
colleagues.[^guo] Divide the model's logits z by a positive temperature T
before applying softmax:

$$
p_T(v) = \operatorname{softmax}(z/T)_v.
$$

A larger T softens the distribution; a smaller one sharpens it. Fit T on
held-out labeled examples rather than choosing it because the output "looks right."
For a fixed position, positive temperature scaling preserves the order of its
logits, while changing the confidence values.

For a diffusion model, a sensible experiment would compare:

1. One temperature shared across decoding.
2. Separate temperatures for broad mask-ratio or decoding-stage groups.
3. Calibration fitted on masked reference text versus calibration fitted on
   states visited during generation.

**These are experiment suggestions, not a claim that the 2017 paper solved
diffusion-LM calibration.** That paper studied classification. A generated
context can differ from a randomly masked training example, and changing the
probabilities used for decoding can change which contexts the model visits next.
The final decoder must therefore be evaluated again.

There is a broader warning here. Ovadia and colleagues, at NeurIPS 2019, found
that calibration on familiar classification data does not guarantee calibration
after the input distribution changes.[^shift] That is not a diffusion-specific
result, but it is a good reason to test a diffusion calibrator on new domains
rather than assuming its validation-set performance will carry over.

### B. Use prediction history before committing: DecoCal

DecoCal does not trust only the current round. It keeps a distribution for each
position that combines current and earlier predictions.[^decocal]

Its history update is a **weighted geometric combination** of distributions,
implemented by combining their log probabilities and normalizing. The weight
depends on how much the current distribution differs from the stored one,
measured using KL divergence.

The practical idea is easier than the mathematics:

1. Predict the next candidates.
2. Compare them with the history at each position.
3. Reveal a token only when the history-based confidence passes a threshold
   **and** the current and history-based top choices agree.
4. Re-mask some earlier commitments when a consistency check indicates they
   should be reconsidered.

The method also uses a cool-down period and a remasking budget, so a position
cannot keep flipping without limit. If no token passes the normal reveal checks,
it falls back to revealing a high-confidence candidate to keep decoding moving.

![DecoCal's workflow showing historical confidence aggregation, confidence and consistency checks before unmasking, and corrective remasking with a cool-down.]({{ '/assets/img/posts/diffusion-confidence/decocal-2026-figure-1.png' | relative_url }}){: style="display: block; width: 100%; height: auto; margin: 1rem auto; background: white;" }

*Figure 3. Reproduced from Figure 1 of Xu, Zhang, and Wan,
["DecoCal: Decoding with Calibration in Diffusion Large Language Models"](https://aclanthology.org/2026.acl-long.545/),
ACL 2026. Read left to right: combine prediction history, check whether to reveal
a token, and allow correction of an earlier commitment. Cropped from the PDF;
the diagram is unchanged.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

**What does the evidence show?**

In Table 1, LLaDA-1.5's GSM8K accuracy rises from **58.98%** with vanilla
decoding to **63.00%** with DecoCal, while average decoding steps fall from
**256** to **174.01**. But another baseline, Tolerator, reaches **73.09%**
on that same task. DecoCal is not the best method in every setting.

The paper also measures ECE on **200 GSM8K sequences**, using **20
equal-width bins**. Its Table 3 reports:

| Reported ECE summary | Vanilla | DecoCal |
| --- | ---: | ---: |
| Mean | 0.5480 | 0.3283 |
| Last | 0.3818 | 0.2158 |
| Min | 0.1647 | 0.2515 |

Lower ECE is better. The mean and last-token summaries improve, but the minimum
summary worsens. The paper's short description also does not fully spell out how
correctness labels and the minimum/mean/maximum sequence summaries are constructed.
These results are useful evidence, but not a comprehensive calibration guarantee
across tasks, generation stages, or models.

Finally, fewer decoding rounds are not automatically lower wall-clock latency:
storing and combining distributions adds work. The paper provides a separate
runtime comparison, and some Dream settings use **more** steps than vanilla.

### C. Keep the option to undo a choice: ReMDM

**ReMDM**, at NeurIPS 2025, introduces a remasking sampler that can be used
with pretrained masked diffusion models.[^remdm] Rather than making every
revealed token permanent, it gives tokens a chance to become masked again.

The paper explores several remasking schedules. One confidence-based variant
assigns more remasking probability to tokens with lower stored confidence.
Importantly, this confidence is recorded **when the token was last revealed**;
it is not a fresh correctness estimate from an independent verifier.

The intuition is: spend another round on choices that might need repair.
The paper reports improvements in sample quality and in how quality scales
with extra computation.

This addresses **correctability**, not automatically **probability calibration**.
More revision can also waste work or undo a good choice, so the schedule matters.

### D. Adjust the work to the uncertainty: CadLLM

CadLLM takes a resource-allocation view.[^cadllm] Instead of using fixed settings
throughout generation, it adapts:

- Block size: how much text is being worked on together.
- Refinement budget: how much effort to spend.
- Candidate vocabulary size: how many token options to consider.
- Reveal threshold: how strict the decoder is before committing.

For example, a high-confidence region can use a larger block, while an uncertain
region gets more careful refinement. Its threshold also changes with generation
progress.

The paper reports throughput gains of **1.1--2.28 times** on LLaDA, using a single
H100 GPU. The speedup numbers in Table 1 are relative to the **Fast-dLLM threshold
baseline** at the same generation length, not a universal speedup over every
competing method. Accuracy trade-offs depend on the task and setting.

Despite "calibration" in the title, this is primarily an **adaptive decoding
controller**. A throughput improvement is not a measurement that a score of 0.90
now means 90% correctness.

There is another subtlety: narrowing the candidate vocabulary and renormalizing
over it changes what a probability means. A probability within the selected
candidate set should not be treated as an unchanged full-vocabulary confidence.

### E. Account for relationships between tokens: Adaptive Parallel Decoding

Adaptive Parallel Decoding combines the diffusion model's individual token
probabilities with a small autoregressive model's probability for the token
sequence.[^apd]

The small model supplies information about how candidate tokens fit together.
The method uses a multiplicative mixture and chooses parallel groups adaptively,
rather than always revealing a fixed number of tokens.

This tackles the dependency problem behind examples like "She walk."
It brings extra model cost and tunable speed-quality trade-offs. The auxiliary
model's probability is also not a certificate of factual truth.

## 5. How should we test whether calibration really improved?

Here is the evaluation I would want to see. This is a proposed checklist, not
a claim that one existing paper has completed it.

**First, define the event being predicted.**

- For masked-text reconstruction: did the model recover the reference token?
- For a finished math answer: did it pass the answer checker?
- For code: did it pass the tests?
- For factual answers: was the claim correct and supported?

These need different labels and may need different confidence estimators.

**Then, separate calibration from quality and speed.**

1. **Reliability diagrams:** among predictions near 0.80 confidence, what
   fraction were correct? Include the number of examples in each bin.
2. **ECE:** summarize the confidence-accuracy gap, but report the binning rule.
   ECE can change with binning and can hide problems in small groups.[^guo]
3. **A proper scoring rule:** for a binary correctness event, the Brier score
   averages (c-y)2, with y=1 for correct and y=0 otherwise. For a full
   token distribution, use an appropriate distribution-level score, such as
   negative log-likelihood.
4. **Risk versus coverage:** if we act only on high-confidence predictions,
   how many do we retain, and how often are those retained predictions wrong?
5. **Task quality and actual latency:** report answer accuracy, tokens per
   second, memory, hardware, batch size, and decoding budget separately.

Break these results down by mask ratio, decoding stage, prompt length, task,
and domain. Compare predictions on all masked positions with the subset that
the decoder actually selects. Selecting only the highest-confidence positions
changes the population being evaluated.

Use separate data for fitting calibration, tuning decoder thresholds, and final
testing. Because many token decisions come from the same prompt, uncertainty
intervals should account for dependence within prompts rather than treating every
token as an independent sample.

And keep the toy example in mind: good individual-token calibration does not
remove joint sampling errors. That needs its own evaluation.

## 6. The open problem: knowing when to wait, revise, or ask for help

The papers point toward a system that makes three kinds of decisions:

- **Reveal** when there is enough evidence.
- **Wait or revise** when more context could change the choice.
- **Verify externally** when internal confidence is not enough.

A useful next experiment would combine a history-aware decoder with held-out
stage-aware calibration, then compare it against simpler baselines at the same
latency budget. Does it improve the confidence of *selected* tokens, not just
the average confidence across all positions? Does it still work on a new domain?
Does remasking repair the important errors rather than merely changing words?

For math or code, a checker may provide a stronger signal than another softmax
score. For factual answers, retrieval and source checking may help. These are
potential directions, not established guarantees from the papers reviewed here.

The main lesson is simple:

> **Confidence is not correctness. Stability is not truth. And parallel prediction
> is not the same as jointly consistent generation.**

Diffusion makes the timing of a decision unusually visible. Calibration can help
make the confidence number meaningful; a good decoder still has to decide how to
use it.

## References and suggested reading

The main sources below are published at ICML, NeurIPS, or ACL. **Findings of ACL**
is identified separately from the ACL main conference. All explanations and toy
examples above are original summaries; reported measurements are attributed to
their papers.

Start with MDLM for the modeling idea, Guo et al. for calibration, and DecoCal
for the intersection. Then read ReMDM and Adaptive Parallel Decoding to understand
why calibration alone does not solve decoding.

[^sedd]: Aaron Lou, Chenlin Meng, and Stefano Ermon. 2024. [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://proceedings.mlr.press/v235/lou24a.html). **ICML 2024**, PMLR 235, pp. 32819--32848. The SEDD model; background on discrete score-based diffusion.

[^mdlm]: Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T Chiu, Alexander Rush, and Volodymyr Kuleshov. 2024. [Simple and Effective Masked Diffusion Language Models](https://papers.nips.cc/paper_files/paper/2024/hash/eb0b13cc515724ab8015bc978fdde0ad-Abstract-Conference.html). **NeurIPS 2024**, vol. 37, pp. 130136--130184. See Sections 3.2--3.5 for masking, carry-over unmasking, and the training objective.

[^llada]: Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, and Chongxuan Li. 2025. [Large Language Diffusion Models](https://papers.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html). **NeurIPS 2025**, Main Conference. The LLaDA paper.

[^guo]: Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. 2017. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). **ICML 2017**, PMLR 70, pp. 1321--1330. See Figure 1, Section 2, and Section 4. This is a classification calibration paper, not a diffusion-LM paper.

[^shift]: Yaniv Ovadia, Emily Fertig, Jie Ren, Zachary Nado, D. Sculley, Sebastian Nowozin, Joshua Dillon, Balaji Lakshminarayanan, and Jasper Snoek. 2019. [Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift](https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html). **NeurIPS 2019**, vol. 32. A classification benchmark of uncertainty under distribution shift, not a diffusion-LM study.

[^apd]: Daniel Israel, Guy Van den Broeck, and Aditya Grover. 2025. [Accelerating Diffusion LLMs via Adaptive Parallel Decoding](https://papers.neurips.cc/paper_files/paper/2025/hash/4c7d31b2da05a17f15101db5b37a1e24-Abstract-Conference.html). **NeurIPS 2025**, Main Conference. See Sections 2.2 and 3 for the dependency problem and the auxiliary autoregressive model.

[^decocal]: Fan Xu, Huixuan Zhang, and Xiaojun Wan. 2026. [DecoCal: Decoding with Calibration in Diffusion Large Language Models](https://aclanthology.org/2026.acl-long.545/). **ACL 2026**, Volume 1: Long Papers, pp. 11866--11880. DOI: [10.18653/v1/2026.acl-long.545](https://doi.org/10.18653/v1/2026.acl-long.545). See Figure 1; Sections 3.2--3.5; Tables 1, 3, and 4; and Section 4.7.

[^remdm]: Guanghan Wang, Yair Schiff, Subham Sahoo, and Volodymyr Kuleshov. 2025. [Remasking Discrete Diffusion Models with Inference-Time Scaling](https://papers.neurips.cc/paper_files/paper/2025/hash/d877ea0dd78bdbe54830670618c1de09-Abstract-Conference.html). **NeurIPS 2025**, Main Conference. See Section 4.1 for confidence-based remasking and Section 4.2 for when to activate revision.

[^cadllm]: Jucheng Shen, Gaurav Sarkar, Yeonju Ro, Sharath Nittur Sridhar, Zhangyang Wang, Aditya Akella, and Souvik Kundu. 2026. [Improving the Throughput of Diffusion-based Large Language Models via a Training-Free Confidence-Aware Calibration](https://aclanthology.org/2026.findings-acl.478/). **Findings of ACL 2026**, pp. 9826--9837. DOI: [10.18653/v1/2026.findings-acl.478](https://doi.org/10.18653/v1/2026.findings-acl.478). See Figure 1(a), Sections 3--4, and Table 1.

*Figure permissions: the ICML 2017
[publication agreement](https://media.nips.cc/Conferences/ICML2017/permission_to_publish_icml2017.pdf)
and the ACL Anthology's [copyright policy](https://aclanthology.org/faq/copyright/)
provide CC BY 4.0 licensing for the reproduced figures. Each caption credits the
authors, links the original paper and license, and identifies the crop. Copyright
remains with the respective rights holders.*
