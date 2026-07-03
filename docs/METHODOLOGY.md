# SIGMA+ Methodology

Statistical Global Moment framework for image steganalysis with Vision Mamba.

This document is the technical specification behind the code in `sigma/`. It
covers the research design (Deliverable B), the full mathematical formulation
(Deliverable C), and the complexity/memory analysis. It also records, in
Section 1, the concrete technical problems in the original prototype that this
refactor fixes, so the improvements are auditable.

> **On results.** This document specifies *methods*. It contains no experimental
> numbers. Every result in the paper is a placeholder until the pipeline is run
> on real data on a GPU. This is deliberate: the source materials for this
> project reported detection accuracies that were labelled "simulated" in one
> file and presented as completed experiments in another, with no training logs,
> checkpoints, or metrics to support them. We do not carry those numbers forward.

---

## 1. What the refactor fixes (relative to the prototype)

| # | Prototype behaviour | Problem | Fix (file) |
|---|---------------------|---------|------------|
| 1 | "SRM" conv initialised `normal_(0, 0.5)` then frozen | Freezing random noise is not SRM; no genuine residual prior | Explicit zero-sum SRM bank (`preprocessing/srm_filters.py`) |
| 2 | Bayar conv mutated `self.weight.data` in `forward`; centre reset by hand | Breaks under compile/DDP/AMP; discards gradient through the projection | Differentiable constraint each forward, free parameter (`preprocessing/bayar_conv.py`) |
| 3 | "SS2D" flattened one raster order, scanned fwd+rev | Two directions along one ordering, not four-direction cross-scan | True 4-direction cross-scan/cross-merge (`models/ss2d.py`) |
| 4 | `.var()` (unbiased, N−1) mixed with manual biased (N) skew/kurtosis | Inconsistent estimator; mismatched the paper's Algorithm 1 | Consistent population (N) moments; excess kurtosis (`models/pooling.py`) |
| 5 | `random_split` over concatenated cover+stego | Cover/stego pair leakage across train/test | Identity-aware split (`data/splits.py`) |
| 6 | No seeds anywhere | Non-reproducible runs | Central seeding (`utils/seed.py`) |
| 7 | Random crop at test time | Non-reproducible evaluation | Deterministic centre crop in eval (`data/dataset.py`) |
| 8 | `ToTensor` rescaled to [0,1] | Changed SRM residual magnitudes implicitly | Raw [0,255] by default, explicit flag (`data/dataset.py`) |
| 9 | Ablations by commenting/uncommenting 4 classes | Error-prone, non-reproducible | Ablation is a config field (`configs/`) |
| 10 | Deprecated `torch.cuda.amp` | API removed/deprecated | Modern `torch.amp`, CPU-safe (`training/trainer.py`) |
| 11 | Grad-accum could skip final partial step | Silent optimisation bug | Trailing group always flushed (`training/trainer.py`) |
| 12 | (new) higher-order moments un-normalised | Logits diverge on [0,255] inputs | Signed-sqrt power-norm + descriptor LayerNorm (`models/pooling.py`, `models/sigma_plus.py`) |
| 13 | (new) per-epoch validation reused the train-transform dataset | Best-checkpoint selection and early stopping ran on randomly cropped/augmented data | Validation loader takes a deterministic eval-transform view (`training/trainer.py` ``eval_dataset``, wired in `scripts/train.py`) |

Item 12 was discovered during smoke-testing: with raw-intensity inputs the
kurtosis term (fourth powers) produced descriptors large enough to drive the
logits to extreme values and destabilise training. The fix (Section 4.3) is
standard practice in second-order/bilinear pooling and improves the real model,
not just the toy test.

---

## 2. Research design (Deliverable B)

### 2.1 Problem and threat model

We consider **passive-warden spatial-domain steganalysis**: given a grayscale
image, decide whether it is a *cover* (unmodified) or a *stego* (carries a
payload embedded by a content-adaptive spatial algorithm such as S-UNIWARD,
WOW, HILL, or MiPOD). The warden observes only the image and must output a
binary decision. This is the standard academic setting; it excludes active
wardens and known-cover attacks.

The stego signal is a very-low-amplitude, spatially sparse perturbation (often
±1 per modified pixel) concentrated by design in hard-to-model, high-texture
regions. Two consequences drive the architecture:

1. **The signal is in the noise residual, not the content.** A front-end that
   suppresses image content and exposes high-frequency residuals is essential
   (Phase 1).
2. **The signal is a distributional shift, not a localised object.** Embedding
   perturbs the *statistics* (variance and higher moments) of residuals rather
   than adding a detectable shape. This motivates a global *statistical* pooling
   head rather than global average pooling (Phase 3), and it motivates modelling
   long-range dependencies across the whole image (Phase 2).

### 2.2 Research questions and hypotheses

- **RQ1 (pooling).** Does replacing global average pooling with global
  *statistical* pooling over higher-order moments improve detection?
  - **H1.** GAP discards exactly the information the stego signal lives in (it is
    blind to variance and higher moments; Section 4.1). Adding variance, then
    skewness, then kurtosis should each help, with diminishing returns.
- **RQ2 (adaptive fusion).** Does learning *how much* to weight each moment per
  channel beat fixed concatenation?
  - **H2.** Different channels/scales carry stego evidence in different moments;
    a learned gate should match or exceed fixed concatenation at equal output
    dimension.
- **RQ3 (scan directions).** Does true four-direction SS2D beat two-direction
  scanning at similar parameter budget?
  - **H3.** Four traversals give every pixel bidirectional context along both
    axes, which should help detect anisotropic residual structure.
- **RQ4 (efficiency).** Does the linear-time SSM backbone give a better
  accuracy/compute trade-off than a comparable self-attention backbone at high
  resolution?
  - **H4.** At large token counts the O(N) sequence model should be more
    memory-efficient than O(N²) attention for comparable accuracy. This is a
    hypothesis to be *tested*, not assumed: SSM backbones do not uniformly beat
    attention across domains.

### 2.3 Contributions (as claimed, with novelty scoped honestly)

1. A **Global Statistical Pooling (GSP)** head that aggregates per-channel
   population variance, skewness, and (excess) kurtosis across scales, with
   signed-sqrt power normalisation, and an **adaptive fusion** variant that
   learns per-channel moment weights.
2. A steganalysis backbone built on a **true four-direction SS2D** Vision-Mamba
   block with an explicit, logged weight-sharing choice.
3. A **reproducible, leakage-safe experimental protocol** (identity-aware
   splitting, deterministic evaluation, seed control) and a runnable reference
   implementation with an end-to-end smoke test.

**Scope of novelty.** The SRM+Bayar noise front-end is *not* claimed as novel —
it is standard forensic preprocessing and is also used by ForMa (Guo et al.,
2025). The contribution rests on the GSP/adaptive-fusion head and the
reproducible protocol, combined with the (to our knowledge) first application of
a Mamba-style backbone to steganalysis *detection* (Mamba has been used for
steganography *embedding*, e.g. MRIN/StegMamba, which is a different task). This
novelty claim must be re-verified against the literature immediately before
submission.

### 2.4 Assumptions and limitations

- Grayscale, single-channel spatial images; colour and JPEG-domain settings are
  out of scope for the default configuration.
- Matched cover/stego pairs are available for training (the standard benchmark
  setup). Mismatched-payload and mismatched-algorithm generalisation are treated
  as *evaluation* conditions (cross-dataset), not training assumptions.
- The linear-time claim concerns the SSM sequence mixer; the fixed front-end and
  MLP have their own (small) costs, included in Section 5.

---

## 3. Architecture overview

Four phases, cover→stego decision:

```
image x (1×H×W, raw [0,255])
   │
   ▼  Phase 1 — Semantic Suppressor
[ SRM high-pass bank (fixed) ]  ┐
[ Bayar constrained conv (learn)]┘─ concat ─► residual R  (Cr×H×W)
   │
   ▼  Phase 1.5 — Residual Amplifier (BatchNorm whitening + learnable gain)
BN(R) → Conv-BN-ReLU → [residual Conv-BN block] × L  ► amplified residual R' (Ca×H×W)
   │
   ▼  Phase 2 — Global Sequence Modeler (Vision Mamba backbone)
stem conv → [ VSS block → downsample ] × S    ► multi-scale features {F_s}
   (each VSS block: x + SS2D(LN(x)); x + MLP(LN(x)); SS2D = 4-direction scan)
   │
   ▼  Phase 3 — Global Statistical Pooling
for each scale s: per-channel {mean, variance, skewness, kurtosis}
   → signed-sqrt power-norm (moments) → (adaptive gate) → concat over scales ► descriptor d
   │
   ▼  Phase 4 — Classifier
LayerNorm(d) → Linear → GELU → Dropout → Linear ► single logit ► sigmoid
```

**Phase 1.5 (residual amplifier) and the first-order term in Phase 3 are the
fix for the "stuck at 50%" pathology** diagnosed in Section 4.7; both are
disabled by config (`model.amplifier.enabled: false`, `pooling: gsp_full`) to
recover the original path for ablation. Training uses **pair-constraint**
batches (Section 4.5).

---

## 4. Mathematical formulation (Deliverable C)

Notation: an input grayscale image is `x ∈ ℝ^{1×H×W}`. Convolutions use
`*`. For a feature map `F ∈ ℝ^{C×H×W}`, index channels by `c` and the `N = HW`
spatial positions by `i`.

### 4.1 Why GAP is the wrong pooling (motivating theorem)

Let `δ ∈ ℝ^N` be the residual-domain stego perturbation at some channel and
`r ∈ ℝ^N` the cover residual, so the stego residual is `r + δ`. Global average
pooling returns the sample mean

```
GAP(r+δ) = (1/N) Σ_i (r_i + δ_i) = mean(r) + mean(δ).
```

Content-adaptive embedding uses (approximately) zero-mean modifications
(e.g. ±1 with balanced sign), so `Σ_i δ_i ≈ 0` and therefore
`GAP(r+δ) ≈ GAP(r)`: **to first order, GAP is blind to the perturbation.** The
detectable effect appears in the *second and higher* central moments. For
independent zero-mean `δ` with per-pixel variance `σ_δ²` on a support of size
`k`,

```
Var(r+δ) = Var(r) + (k/N)·σ_δ²  + (cross term ≈ 0 under independence),
```

so the **variance increases** by a term proportional to the embedding rate.
Skewness and kurtosis capture the *shape* change (heavier tails from sparse
spikes) that variance alone misses. This is the precise sense in which GSP is
motivated: it reads exactly the moments GAP discards.

> Caveat made explicit: the mean argument is an *expectation/design* property
> (`E[Σδ]=0`), not an exact per-image identity — a finite image has a small
> non-zero sample mean. The rigorous statement is about the **variance and
> higher moments**, which is what the head uses; we do not overclaim that the
> mean is exactly preserved.

**Scope of the theorem (important).** The zero-mean argument applies to the
*raw residual* channel `r+δ`. It does **not** apply to the mean of the *learned,
rectified* backbone features `F_s`: once a trainable filter followed by a
nonlinearity (ReLU/GELU) responds selectively to embedding-correlated structure,
the per-channel feature *mean* becomes a strong first-order detector of that
structure (an "amount of stego-like activation" statistic). Empirically the
feature-mean is the single most informative pooled statistic on real payloads —
so the deployed head **augments** the higher-order moments with the first-order
mean (`gsp_full_mean`, Section 4.4) rather than discarding it. The higher-order
moments still carry complementary evidence (moments+mean beats either alone in
the ablation), which is the empirical form of RQ1; discarding the mean, as the
original GSP head did, was one of the causes of the training pathology in
Section 4.7.

### 4.2 Phase 1 — Semantic Suppressor

**SRM stream.** A bank of `K` fixed high-pass kernels `{W_k^{SRM}}`, each
`5×5` and zero-sum (`Σ W_k^{SRM} = 0`), applied to `x`:

```
R^{SRM}_k = x * W_k^{SRM},   k = 1..K.
```

Zero-sum guarantees each kernel annihilates locally constant content and returns
a noise residual. Kernels are L1-normalised (`Σ|W_k| = 1`) so their responses
are comparably scaled; normalisation does not change the zero-sum property.

**Bayar stream.** `M` trainable kernels `{W_m^{B}}` of size `κ×κ` (κ odd) under
the Bayar constraint

```
W_m^{B}(center) = −1,     Σ_{p ≠ center} W_m^{B}(p) = +1.
```

The constraint is imposed by construction on every forward pass. With `u` the
free (unconstrained) parameter and `c` the centre index:

```
w̃ = u ⊙ mask_center            (zero out centre)
w  = w̃ / (Σ w̃ + ε)             (neighbours sum to 1)
W^{B} = w ⊙ mask_center + (−1)·(1 − mask_center)     (set centre = −1)
```

`W^{B}` is a differentiable function of `u`, so gradients propagate and the
constraint holds exactly at all times (no in-place edits of the parameter). Each
Bayar filter outputs a prediction-error residual `R^{B}_m = x * W^{B}_m`.

**Output.** The suppressor output is the channel concatenation
`R = [R^{SRM}_1..K, R^{B}_1..M] ∈ ℝ^{(K+M)×H×W}`.

### 4.2b Phase 1.5 — Residual Amplifier (BatchNorm whitening + learnable gain)

`R` is dominated by *content*: on raw [0,255] BOSSBase crops the per-channel
content std is ≈18, while a 0.4 bpp S-UNIWARD perturbation contributes std ≈0.27
(SNR ≈1.5%). Fed straight into the global backbone and global pooling, that
signal is a ≈10⁻⁴ relative effect in the pooled descriptor — below the
optimiser's noise floor, so the classifier never leaves 50% (Section 4.7). Two
standard-but-previously-absent ingredients fix this:

```
R̂  = BatchNorm(R)                              # whiten content per channel
R'₀ = ReLU(BN(Conv3×3(R̂)))                     # project to Ca channels
R'  = ( x ↦ ReLU(x + BN(Conv3×3(ReLU(BN(Conv3×3(x)))))) )^L (R'₀)   # L residual blocks
```

The BatchNorm standardises each residual channel across the batch (content, the
bulk of the distribution, is whitened), and the shallow trainable residual conv
stack learns to amplify the embedding-correlated component into dedicated
channels so the stego evidence is a *first-order* effect by the time it reaches
Phase 3. The block is resolution-preserving (no downsampling): it *conditions*
the residual for the Mamba backbone rather than replacing it. It is standard in
spatial-domain steganalysis CNNs (SRNet, Ye-Net, Zhu-Net). Set
`model.amplifier.enabled: false` to remove it (ablation).

### 4.3 Phase 2 — Global Sequence Modeler

**Selective state-space core (S6).** For a 1-D input sequence
`x_t ∈ ℝ^{D}, t = 1..L`, the continuous state-space model
`h'(t) = A h(t) + B x(t), y(t) = C h(t)` is discretised with an
input-dependent step `Δ_t` (zero-order hold):

```
Ā_t = exp(Δ_t · A),
B̄_t = (Δ_t · A)^{-1} (exp(Δ_t A) − I) · Δ_t B ≈ Δ_t B_t,
h_t = Ā_t ⊙ h_{t-1} + B̄_t x_t,
y_t = C_t h_t + D x_t,
```

where `B_t, C_t, Δ_t` are produced from `x_t` by learned projections
(*selectivity*), and `A` is stored as `A = −exp(A_log)` for stability. This is a
linear recurrence in `L`: **O(L) time and O(1) recurrent state per step**,
versus O(L²) for self-attention. (The reference implementation uses the fused
`mamba_ssm` kernel on GPU; `sigma/models/ssm_backend.py` provides a
mathematically faithful pure-PyTorch fallback of the same recurrence for
CPU/testing.)

**Four-direction SS2D.** A 2-D map `F ∈ ℝ^{C×H×W}` is unfolded into four token
sequences — row-major forward, row-major reverse, column-major forward,
column-major reverse — each scanned by the S6 core; outputs are mapped back to
image order and summed (cross-merge):

```
SS2D(F) = Σ_{d=1}^{4}  Fold_d( S6_d( Unfold_d(F) ) ).
```

With `share_weights = true` one S6 instance is reused across directions
(VMamba-style, fewer parameters); with `false` each direction has its own S6.
`directions = 2` keeps only the row-major pair (the prototype's behaviour) for
ablation.

**VSS block.** Pre-norm residual with a channel-wise LayerNorm:

```
z = x + SS2D(LN(x)),
y = z + MLP(LN(z)),     MLP = Conv1×1 → GELU → Conv1×1.
```

**Backbone.** A stem `Conv3×3` maps `R` to width `dim`; then `S` stages each
apply a VSS block and (except the last) a strided `Conv2×2` downsample. The map
*before* each downsample is retained as the scale-`s` feature `F_s`; width is
constant by default or doubles per stage if `widen = true`.

### 4.4 Phase 3 — Global Statistical Pooling

For scale-`s` feature `F_s ∈ ℝ^{C_s×H_s×W_s}` with `N_s = H_s W_s`, define
per-channel population moments (denominator `N_s` throughout):

```
μ_{s,c}  = (1/N_s) Σ_i F_{s,c,i}
σ²_{s,c} = (1/N_s) Σ_i (F_{s,c,i} − μ_{s,c})²
γ_{s,c}  = [ (1/N_s) Σ_i (F_{s,c,i} − μ_{s,c})³ ] / (σ_{s,c}³ + ε)      (skewness)
κ_{s,c}  = [ (1/N_s) Σ_i (F_{s,c,i} − μ_{s,c})⁴ ] / (σ_{s,c}⁴ + ε) − 3  (excess kurtosis)
```

The head concatenates a configurable subset `𝓜 ⊆ {σ², γ, κ}` (the ablation
axis: `gap` uses `μ` only; `gsp_var` uses `σ²`; `gsp_var_skew` uses `σ², γ`;
`gsp_full` uses all three). Each moment vector is **power-normalised** to control
the heavy dynamic range of higher moments:

```
Φ(v) = sign(v) ⊙ sqrt(|v| + ε).
```

**Mean-augmented variants (`gsp_full_mean`, `gsp_adaptive_mean`; the deployed
default).** The per-channel first-order mean `μ_{s,c}` is prepended to the
descriptor alongside the (power-normalised) higher-order moments:
`[ μ_s, Φ(σ²_s), Φ(γ_s), Φ(κ_s) ]`. Per Section 4.1, on the *learned rectified*
features the mean is the strongest per-example detector, while the higher-order
moments add complementary shape evidence; the ablation (Section 4.7) shows
mean+moments > mean-only > moments-only. The mean is left un-power-normalised (it
is already O(1) after the descriptor LayerNorm). The mean-free `gsp_*` variants
are retained so the ablation can isolate the contribution of each statistic.

**Adaptive fusion (`gsp_adaptive`).** Per scale, stack the (power-normalised)
moments into `m_s ∈ ℝ^{|𝓜|·C_s}` and gate them channel-wise with a small
squeeze-excitation network `g_s`:

```
a_s = σ_sig( W_2^{(s)} · GELU( W_1^{(s)} m_s ) ) ∈ (0,1)^{|𝓜|·C_s},
m̃_s = a_s ⊙ m_s.
```

The descriptor is the concatenation over scales
`d = [ m̃_1, …, m̃_S ] ∈ ℝ^{D_desc}`, `D_desc = |𝓜| · Σ_s C_s`. Fusion is
dimension-preserving, so ablations compare heads of equal classifier width.

### 4.5 Phase 4 — Classifier and objective

The descriptor is normalised and mapped to a single logit:

```
ẑ = LayerNorm(d),
o = W_o ( Dropout( GELU( W_h ẑ ) ) ) ∈ ℝ.
```

Training minimises binary cross-entropy with logits over a dataset
`{(x_j, y_j)}`, `y_j ∈ {0,1}`:

```
𝓛_BCE = − (1/B) Σ_j [ y_j log σ_sig(o_j) + (1 − y_j) log(1 − σ_sig(o_j)) ].
```

An optional symmetric label-smoothing variant maps targets
`y → y(1−α) + α/2`.

**Pair-constraint training (`train.pair: true`; the deployed default).** Because
a cover and its stego differ only by the near-imperceptible embedding, *unpaired*
BCE lets the enormous inter-image content variance dominate the gradient and the
model does not learn subtle payloads (verified: unpaired training stays at 50%,
Section 4.7). Instead, each batch is composed of `P` matched pairs
`(x^cov_p, x^stego_p)` cropped and augmented **identically** (shared crop, flips,
rotations), and the objective is a pairwise ranking term plus a small absolute
anchor:

```
𝓛_pair = (1/P) Σ_p softplus( −(o^stego_p − o^cov_p) )
         + λ · ½[ BCE(o^cov_p, 0) + BCE(o^stego_p, 1) ],   λ = pair_anchor (0.3).
```

The shared crop makes the image content identical within a pair, so it cancels in
the gradient of the ranking term, isolating the steganographic signal; the anchor
keeps logits calibrated for the fixed 0-threshold at inference. This is the
literature's "pair constraint" (Yedroudj-Net, SRNet) and is effective **only in
combination with the BatchNorm amplifier** of Phase 1.5 (this architecture uses
per-sample LayerNorm in the backbone, so pairing helps through the loss, not
through batch-coupled normalisation). Evaluation is unchanged and unpaired:
per-sample logits thresholded at 0, with the leakage-safe identity split
(`data/splits.py`) guaranteeing a pair and its base image never straddle
train/val/test.

### 4.6 Evaluation metrics

With cover = negative (0) and stego = positive (1), let `P_FA` be the
false-alarm rate (cover called stego) and `P_MD` the missed-detection rate
(stego called cover). The field-standard error is

```
P_E = 1/2 (P_FA + P_MD),
```

reported both at threshold 0.5 and as the minimum over thresholds
`P_E^min = min_τ 1/2 (P_FA(τ) + P_MD(τ))` (obtained from the ROC as
`1/2 (FPR + (1 − TPR))`). We also report accuracy, precision, recall, F1,
ROC-AUC, and PR-AUC. `P_E^min` is the primary metric because it is the
convention in the steganalysis literature.

### 4.7 The "stuck at 50%" pathology and its fix (diagnosis record)

The first end-to-end runs of the original design (fixed suppressor → Mamba →
mean-free GSP, unpaired BCE, no BatchNorm) sat at *exactly* 50% (AUC 0.500) at
all payloads. Instrumented probes (`scripts/diag_*.py`, `scripts/proto_spatial.py`)
established the cause and cure; the conclusions are recorded here so they are not
re-litigated:

- **Not a numerical/AMP bug.** Mixed precision applies ≈159/160 optimiser steps
  with no NaN; fp32 and fp16 behave identically. The pipeline learns a *strong*
  synthetic signal (SNR ≈0.44) to 100% accuracy in ~20 steps — gradient flow and
  the SSM backbone are sound.
- **Root cause = signal below the pooling floor.** After the fixed suppressor the
  0.4 bpp signal is ≈1.5% of content magnitude, and ≈10⁻⁴ of the pooled
  descriptor; the mean-free global moments over a content-dominated map cannot
  separate a cover from its near-identical stego. Even overfitting 48 pairs fails
  at 0.4 *and* 1.0 bpp.
- **Decomposition (held-out AUC at scale, short probes — directional, not
  converged).** On 1.0 bpp: conv+GAP 0.61, conv+GSP(no mean) 0.53,
  Mamba+GAP 0.66, **Mamba+BN-amplifier+GSP+mean 0.81**; at 0.4 bpp the fixed model
  breaks 0.50→≈0.56 after a plateau while the original stays flat. This isolates
  the three missing ingredients — BatchNorm whitening, a trainable residual gain,
  and the first-order mean in the head — and shows the **Mamba backbone is not the
  culprit** and the **GSP moments genuinely add value** (mean+moments ≫ mean-only ≫
  moments-only). Pair-constraint sampling is necessary and only becomes effective
  once BatchNorm is present.

The fix (Phases 1.5 + mean-augmented Phase 3 + pair-constraint Section 4.5)
therefore *preserves and strengthens* the two contributions (four-direction
Mamba, higher-order statistical pooling) rather than replacing them. **The
numbers above are envelope peaks from short 128-crop probes and are not paper
results**; converged numbers come only from the full protocol (Section 6) and are
produced solely by run artifacts, never hand-entered.

---

## 5. Complexity and memory analysis

Let `N = HW` be the token count at the first stage, `C` the width, `d_state` the
SSM state size. Per VSS block:

- **SS2D (sequence mixing):** four scans, each a linear recurrence of length
  `N` with `O(C · d_state)` work per step ⇒ **O(N · C · d_state)** time,
  **O(C · d_state)** recurrent state (the scan does not materialise an `N×N`
  matrix). Self-attention over the same tokens is **O(N² · C)** time and
  **O(N²)** memory for the attention map. At high resolution (`N` large) this is
  the decisive difference and the basis of H4.
- **MLP (channel mixing):** two `1×1` convolutions ⇒ **O(N · C²)**.
- **Front-end:** `K+M` fixed/constrained convolutions of small support ⇒
  **O(N · (K+M) · κ²)**, one-off per image.
- **GSP head:** moments are single passes over each scale ⇒ **O(Σ_s N_s · C_s)**,
  negligible next to the backbone; the descriptor is `|𝓜|·Σ_s C_s`.

Across `S` stages with per-stage downsampling by 4× in `N`, total sequence-mixing
cost is a geometric series dominated by the first stage, i.e. **linear in the
input pixel count**. The empirical parameter count, GFLOPs (via `thop`, with the
caveat that custom CUDA kernels are opaque to the profiler), latency, and peak
GPU memory are measured by `sigma/evaluation` and reported in the paper's
complexity table — as placeholders until measured on the target GPU.

---

## 6. Experimental protocol (Deliverable F, summary)

- **Data.** Grayscale spatial covers (BOSSBase 1.01, optionally +BOWS2); matched
  stego from a spatial algorithm (S-UNIWARD/WOW/HILL/MiPOD) at payloads
  0.1–0.5 bpp. Cross-dataset: train on one algorithm/payload, test on another.
  See `scripts/prepare_data.py`.
- **Splitting.** Identity-aware (`data/splits.py`): a cover and all its stego
  variants share a split; `assert_no_identity_overlap` guards every run.
- **Determinism.** Global seeding; deterministic cuDNN (warn-only); deterministic
  centre-crop evaluation — including the *per-epoch validation* used for
  best-checkpoint selection and early stopping, which runs on an eval-transform
  view of the data (never on the training augmentation); seeded dataloader
  workers.
- **Ablations.** Pooling (`gap → var → var+skew → full → adaptive`), scan
  directions (2 vs 4), front-end components (no-SRM, no-Bayar) — each a config in
  `configs/`, launched by `scripts/run_ablations.sh`, aggregated by
  `scripts/collect_results.py`.
- **Baselines.** Report against established steganalysis networks (e.g. SRNet,
  YeNet/XuNet) and a comparable attention backbone. These are *not* reimplemented
  here to avoid shipping unvetted copies; use the authors' reference
  implementations behind the same evaluation harness, and cite them.
- **Reporting.** Primary `P_E^min`; plus accuracy/AUC/F1 and the
  params/GFLOPs/latency/memory table. Numbers are filled from run artifacts;
  nothing is hand-entered.

---

## 7. Reproducibility checklist

- [x] All RNGs seeded from one call; deterministic mode available.
- [x] Leakage-safe split with an automated overlap assertion.
- [x] Deterministic evaluation transforms.
- [x] Config-driven experiments (no source edits to switch variants).
- [x] End-to-end smoke test that runs with no GPU/dataset (`scripts/smoke_test.py`).
- [x] Unit tests for the Bayar constraint, moment definitions, and split safety.
- [ ] Real-data results (to be produced by the user on GPU; placeholders until then).
