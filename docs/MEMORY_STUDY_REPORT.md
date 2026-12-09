# Does Next-Latent Prediction Preserve Task-Relevant Memory?

**Exploratory report | November 15, 2026**

## Abstract

Next-Latent Prediction (NextLat) adds an auxiliary latent-state prediction objective to next-token training. This report asks whether that objective changes how well a transformer retains and retrieves earlier task-relevant information after distractors. We compare next-token prediction (NTP) and NextLat on a four-cue delayed-recall task, vary training-delay schedules and token supervision, and evaluate both native recall and frozen linear probes. In the dense-delay, response-supervised condition, NextLat performs better at delay 64 on native recall and all three probes, although it is not better at every tested delay. The results are exploratory: there are three seeds, test families were previously examined, and an affine-OLS discrepancy with the workbook remains unresolved. The experiment measures accessible memory, not compression-induced forgetting.

## 1. Motivation and research question

Shai et al. study whether transformer residual states linearly represent belief states of partially observed data-generating processes [1]. NextLat proposes an auxiliary objective that predicts future latent states, encouraging predictive representations with coherent dynamics [2].

The present experiment combines these perspectives around a narrower question:

> Does NextLat change how well useful information from earlier in a sequence remains available for retrieval after distractors, compared with NTP?

The objective itself is not new; it comes from NextLat. The experimental contribution is a delayed-retrieval evaluation with controlled memory stress and representation probes. The cue task does not directly test Bayesian belief-state geometry, and the current results do not establish that compression causes forgetting.

## 2. Task and models

Each example contains four binary cues, a nuisance tag, distractor tokens, a query index, and the answer:

```text
BOS CUE_1 CUE_2 CUE_3 CUE_4 TAG NOISE... QUERY_INDEX ANSWER EOS
```

The query arrives after the distractors. Training delays are sparse (`4, 8, 16`) or dense (every integer from `4` through `16`). Evaluation uses delays `4, 8, 12, 16, 24, 32, 48, 64`.

The memory controls cross four factors:

| Factor | Conditions |
|---|---|
| Model objective | NTP, NextLat |
| Delay schedule | Sparse, dense |
| Token supervision | Full, response-only |
| Training seeds | 1237, 1238, 1239 |

This gives 24 model runs. Each run was first trained to 2,000 updates and then continued to 6,000 total updates, with batch size 32: 192,000 sequence presentations per model. The small model has two transformer layers, four attention heads, and width 128.

A separate, previously recorded Path-Star result is 18.625% sampled full-path accuracy for NTP and 98.630% for NextLat on one matched seed. It is context, not a result of the four-cue experiment.

## 3. Training objectives

### 3.1 NTP and NextLat

Let \(x_t\) be the token at position \(t\), and \(h_t\) the transformer state after processing the prefix through \(x_t\). Standard next-token prediction minimizes cross-entropy over supervised positions \(\mathcal{M}\):

$$
\mathcal{L}_{\mathrm{NTP}}
=
-\frac{1}{|\mathcal{M}|}
\sum_{(t,i)\in\mathcal{M}}
\log p_\theta(x_{t+1}^{(i)} \mid x_{\leq t}^{(i)}).
$$

NextLat additionally predicts future latent states. Given the next observed token, its dynamics model predicts:

$$
\hat h_{t+1}=g_\phi(\hat h_t, e(x_{t+1})),
\qquad \hat h_t=h_t.
$$

The state-matching term is named MSE in the configuration, but this implementation uses Smooth L1 against a detached teacher state:

$$
\mathcal{L}_{\mathrm{MSE}}
=
\operatorname{SmoothL1}\!\left(\hat h_{t+1},
\operatorname{stopgrad}(h_{t+1})\right).
$$

The KL term matches the next-token distributions produced by the actual and predicted states:

$$
q_{t+1}=\operatorname{softmax}(W_{\mathrm{LM}}h_{t+1}),
\qquad
p_{t+1}=\operatorname{softmax}(W_{\mathrm{LM}}\hat h_{t+1}),
$$

$$
\mathcal{L}_{\mathrm{KL}}=D_{\mathrm{KL}}(q_{t+1}\|p_{t+1}).
$$

An optional auxiliary CE term instead predicts the ground-truth next-next token from the predicted state. The total objective is:

$$
\mathcal{L}
=
\mathcal{L}_{\mathrm{NTP}}
+\lambda_{\mathrm{MSE}}\mathcal{L}_{\mathrm{MSE}}
+\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}
+\lambda_{\mathrm{CE}}\mathcal{L}_{\mathrm{CE}}.
$$

For these memory controls, one shared `lambda_aux` sets both \(\lambda_{\mathrm{MSE}}\) and \(\lambda_{\mathrm{KL}}\) to 1 for NextLat; \(\lambda_{\mathrm{CE}}=0\). NTP has no NextLat auxiliary loss. The prediction horizon is three steps.

In the response-only condition, NTP/KL token losses are restricted to ANSWER/EOS, while latent Smooth L1 remains active on context transitions. Thus response-only does not mean all context training is removed.

## 4. Frozen-state probes

At each tested delay, the probe reads the model state immediately before the query index arrives. The four cue bits are the primary labels. Probes are fitted on separate families at delays 4, 8, and 16 (1,024 examples per delay), then evaluated on held-out probe families.

For OLS and Ridge, features are standardized using probe-training statistics. With standardized state \(\tilde h_i\), target vector \(y_i\), weights \(B\), and intercept \(b\):

$$
\hat y_i=B^\top\tilde h_i+b,
\qquad
(\hat B,\hat b)_{\mathrm{OLS}}
=\arg\min_{B,b}\sum_i\|y_i-B^\top\tilde h_i-b\|_2^2.
$$

Ridge adds an L2 penalty with \(\alpha=1\):

$$
(\hat B,\hat b)_{\mathrm{Ridge}}
=\arg\min_{B,b}
\left[
\sum_i\|y_i-B^\top\tilde h_i-b\|_2^2
+\alpha\|B\|_F^2
\right].
$$

The CE probe uses four bias-free two-class linear heads on raw final-normalized states. For cue \(j\), its logits are \(z_{ij}=W_jh_i\); softmax and cross-entropy train the probe to classify the cue bit. This is an adaptation of the released NextLat linear heads. It is separate from the optional \(\lambda_{\mathrm{CE}}\) training loss above. The backbone is frozen for all probes.

OLS and Ridge are reported at the embedding, both residual blocks, their concatenation, and final normalization. CE is reported on the final-normalized state.

## 5. Results

### 5.1 Primary comparison at delay 64

Dense training and response supervision are the primary condition. Values are mean +/- sample standard deviation over three training seeds. Probe accuracy is averaged bitwise over four balanced binary cues, so chance is 50%; an exact match on the full four-bit vector would have 6.25% chance.

| Metric | NTP | NextLat |
|---|---:|---:|
| Native unrestricted answer recall | 60.3 +/- 12.8% | 79.9 +/- 4.5% |
| Affine OLS cue probe | 58.3 +/- 9.6% | 84.7 +/- 12.6% |
| Ridge cue probe | 55.5 +/- 5.9% | 86.4 +/- 11.0% |
| Official linear CE cue probe | 57.0 +/- 6.0% | 82.7 +/- 7.1% |

![Cue-probe results across delays and hidden-state sites](../reproduction/notebook_memory_20261115_144226/probes/probe_results.png)

*Figure 1. Probe accuracy across retention delays, representation sites, and probe objectives.*

### 5.2 All training conditions at delay 64

| Condition | Native answer accuracy (%) | OLS cue-bit accuracy (%) | CE cue-bit accuracy (%) | Individual-model gate (seeds/3) |
|---|---:|---:|---:|---:|
| Dense / full / NTP | 18.2 +/- 19.7% | 52.5 +/- 0.7% | 51.3 +/- 0.1% | 2/3 |
| Dense / full / NextLat | 40.6 +/- 14.2% | 52.1 +/- 5.5% | 59.1 +/- 5.5% | 2/3 |
| Dense / response / NTP | 60.3 +/- 12.8% | 58.3 +/- 9.6% | 57.0 +/- 6.0% | 3/3 |
| Dense / response / NextLat | 79.9 +/- 4.5% | 84.7 +/- 12.6% | 82.7 +/- 7.1% | 3/3 |
| Sparse / full / NTP | 22.3 +/- 20.9% | 48.2 +/- 4.3% | 52.3 +/- 1.0% | 3/3 |
| Sparse / full / NextLat | 9.2 +/- 8.1% | 50.2 +/- 2.7% | 61.6 +/- 4.8% | 3/3 |
| Sparse / response / NTP | 61.6 +/- 9.4% | 57.9 +/- 1.8% | 63.6 +/- 1.7% | 3/3 |
| Sparse / response / NextLat | 77.7 +/- 8.9% | 78.3 +/- 19.2% | 82.4 +/- 12.6% | 3/3 |

Native accuracy is exact answer-token accuracy over the full vocabulary. OLS and CE are accuracy averaged across the four binary cue bits decoded from the pre-query state. Values are mean +/- sample SD across seeds. The individual-model gate counts seeds with at least 95% native accuracy on the evaluation set at every trained delay (dense: 4–16; sparse: 4, 8, 16); it does not refer to delay 64. Each dense/full model passes individually for 2/3 seeds, but only 1/3 dense/full seed pairs pass the pre-specified matched-model gate, which requires both NTP and NextLat to pass.

### 5.3 Workbook reconciliation

The new run agrees with the workbook on native recall, Ridge, and CE values in the primary condition. Its OLS values do not: the workbook reports 56.3 +/- 4.0% for NTP and 83.4 +/- 11.3% for NextLat, while this run reports 58.3 +/- 9.6% and 84.7 +/- 12.6%. The OLS discrepancy must be reconciled against the exact probe inputs, feature caches, and analysis version before the values are treated as final. See the [workbook](../../SDL_Project.xlsx) and the raw [per-seed probe results](../reproduction/notebook_memory_20261115_144226/probes/per_seed.csv).

## 6. Interpretation and limitations

The primary condition suggests that NextLat can improve long-delay answer recall and linear accessibility of cue information in this task. The result is not universal: NTP has higher native recall at delays 24, 32, and 48. Probe accuracy measures what a specified readout can decode, not all information present in a state; low linear accuracy does not prove that information was erased.

The future-query audit passed for 24 models and 768 perturbations: changing the query did not change the state before the query. This checks for future-query leakage; it does not establish that either auxiliary loss caused better memory.

Other limitations:

- Only three training seeds were used, and test families had previously been examined.
- All models were extended from 2,000 to 6,000 updates after validation learning failures, with early test results already visible.
- Dense/full learning gates are incomplete.
- The current objective ties \(\lambda_{\mathrm{MSE}}\) and \(\lambda_{\mathrm{KL}}\), so their individual effects are unknown.
- Full causal attention remains available, and no hard memory-capacity bottleneck is imposed.
- The OLS discrepancy with the workbook is unresolved.

The current result therefore supports a narrow exploratory claim about memory performance in one synthetic task. It does not show that NextLat's compact-world-model objective causes compression-induced forgetting or that the advantage generalizes to planning or language tasks.

## 7. Next experiments

1. **Confirmatory evaluation.** Freeze the protocol, then test on newly generated distractor sequences unseen during training or model selection; preregister delay-64 recall and add seeds.
2. **Separate the auxiliary losses.** Compare NTP, MSE-only, KL-only, and MSE+KL with independent \(\lambda_{\mathrm{MSE}}\) and \(\lambda_{\mathrm{KL}}\). Keep training masks and budgets matched.
3. **Vary memory load.** Test longer delays and more cues while tracking in-distribution learning gates.
4. **Impose a real bottleneck.** Restrict access to the original cue tokens and vary the capacity of a summary state; changing predictor-MLP width alone is not a memory bottleneck.
5. **Test belief-state geometry directly.** Add partial or noisy observations with a known Bayesian posterior, then probe posterior recovery across layers.
6. **Extend across task families.** After the protocol is stable, apply the same memory-stress and probing design to partially observable planning and controlled long-context language retrieval. The contribution would be a cross-task test of memory retention, not simply another broad benchmark comparison.

## References

1. A. S. Shai et al. *Transformers Represent Belief State Geometry in their Residual Stream.* [arXiv:2405.15943](https://arxiv.org/abs/2405.15943).
2. J. Teoh et al. *Next-Latent Prediction Transformers Learn Compact World Models.* [arXiv:2511.05963](https://arxiv.org/abs/2511.05963).
3. NextLat official probe implementation, pinned commit [`3770be6`](https://github.com/JaydenTeoh/NextLat/tree/3770be6009cea2b3c455a9ce7f2ca88b504bb955).

## AI use disclosure

An AI coding assistant (Copilot in VS Code) assisted with experiment notebook and script development and debugging, and with drafting and editing this report, including LaTeX conversion. Numerical results are taken from saved experiment outputs. The authors are responsible for reviewing and validating the final code, analyses, references, and text.

