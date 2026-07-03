# Five-Reviewer Simulation (Deliverable J)

A simulated IEEE-style review panel for the SIGMA+ submission *in its current
state* (methods complete, code runnable and tested, **all experimental results
still placeholders**). Each review gives strengths, concerns, and required
revisions, with an indicative recommendation. Scores use the common IEEE scale:
1 = strong reject, 2 = reject, 3 = weak reject, 4 = weak accept, 5 = accept,
6 = strong accept.

The single most consequential fact for every reviewer: **there are no results
yet.** No panel would accept the paper as-is; the reviews therefore focus on
(a) whether the method and framing are sound and (b) exactly what must be
produced to make it acceptable. This is the honest state of the work.

---

## Reviewer 1 — Steganalysis / Information Forensics

**Summary.** Applies a Vision-Mamba backbone and higher-order statistical pooling
to spatial steganalysis, with an SRM+Bayar residual front-end.

**Strengths.**
- The motivation (payload lives in residual *statistics*, not localised
  structure) is correct and is stated formally rather than hand-waved.
- Leakage-safe, identity-aware splitting is exactly right for steganalysis and is
  too often gotten wrong; the automated overlap assertion is a good touch.
- Reporting minimum $P_E$ as the primary metric matches field convention.

**Concerns.**
- **No experiments.** Without results on BOSSBase/BOWS2 at a payload sweep, the
  central claims are untested. This is disqualifying until fixed.
- Baseline set must be strong and current: SRNet is a must; add at least one
  recent (2022+) steganalyser, not only older CNNs, or reviewers will consider
  the comparison dated.
- The SRM+Bayar front-end is standard (and used by ForMa). The paper concedes
  this, but must make sure the *net* novelty (GSP head + protocol + first Mamba
  detector) is clearly the load-bearing contribution.
- Cross-dataset (mismatched algorithm/payload) results are essential for a
  steganalysis venue; the two-row placeholder table must be filled.

**Required revisions.** Full payload sweep (0.1–0.5 bpp) on a standard cover set;
$\geq$3 baselines including SRNet and a recent method; cross-dataset evaluation;
statistical significance (multiple seeds).

**Recommendation:** 3 (weak reject) now; **4–5 achievable** with the above.

---

## Reviewer 2 — Machine Learning / Representation Learning

**Strengths.**
- The pooling ablation ($\textsc{gap}\to$ variance $\to$ +skew $\to$ full $\to$
  adaptive) is well-designed and isolates the contribution of each moment.
- Power normalisation + descriptor LayerNorm is the correct fix for higher-order
  moment conditioning and is properly credited to the second-order pooling
  literature.
- Dimension-preserving adaptive fusion means the ablation compares equal-width
  classifiers — a fair comparison.

**Concerns.**
- Need evidence the *adaptive* fusion helps beyond fixed concatenation; if it
  does not, say so plainly — a negative result here is still informative.
- The linear-time advantage is asserted; it must be *measured* (params, GFLOPs,
  latency, peak memory) against an attention backbone at matched accuracy, at
  the actual working resolution.
- Overfitting risk at high resolution with limited covers; report train/val gaps
  and any regularisation sensitivity.

**Required revisions.** Fill the efficiency table with measured numbers;
report adaptive-vs-fixed fusion honestly; multiple-seed error bars.

**Recommendation:** 4 (weak accept) *conditioned* on results; 3 without them.

---

## Reviewer 3 — Computer Vision / State-Space Models

**Strengths.**
- Correct, explicit four-direction SS2D (cross-scan/cross-merge), with the
  weight-sharing choice surfaced as a logged option — better engineering than
  most Mamba-vision papers.
- Correctly attributes SS2D to VMamba and the 1-D selective SSM to Mamba
  (a common miscitation the paper avoids).

**Concerns.**
- Justify four directions empirically (the 2-vs-4 ablation must be filled); it is
  plausible but not guaranteed to help on residual inputs.
- A pure-PyTorch fallback scan is provided for portability; make explicit that
  all *reported* results use the fused CUDA kernel, and that the fallback is for
  testing only (it is stated in code; put it in the paper's repro note).
- Consider whether a simpler bidirectional scan or a small CNN/attention hybrid
  would match — reviewers will ask "is Mamba necessary?".

**Required revisions.** Scan-direction ablation; explicit kernel-vs-fallback
statement; ideally one hybrid/attention control.

**Recommendation:** 4 (weak accept) with results.

---

## Reviewer 4 — Theory / Statistical Signal Processing

**Strengths.**
- The GAP-blindness argument is essentially correct and, importantly, the paper
  states the mean property as an *expectation* rather than an exact identity, and
  bases the rigorous claim on variance/higher moments. This restraint is
  appreciated.
- The variance-increase relation under sparse zero-mean embedding is a clean,
  checkable statement.

**Concerns.**
- The independence assumption for the variance relation is idealised (adaptive
  embedding is spatially correlated); add a sentence acknowledging this and, if
  possible, an empirical residual-moment plot (cover vs. stego) to support the
  mechanism.
- Excess-kurtosis estimator variance is high on small supports; discuss
  stability (the power-norm helps, but note it).

**Required revisions.** Add the assumption caveat; include the cover-vs-stego
moment-distribution figure (the code already generates it) as empirical support.

**Recommendation:** 4 (weak accept); the theory is sound, the empirics must catch up.

---

## Reviewer 5 — Reproducibility / Open Science (and research integrity)

**Strengths.**
- Genuinely reproducible: single-call seeding, deterministic evaluation,
  config-driven ablations (no source edits), an end-to-end smoke test that runs
  with no GPU or dataset, and unit tests for the load-bearing components (Bayar
  constraint, moment definitions, split safety).
- **Results discipline is exemplary and unusual:** the paper ships with every
  number as a visible placeholder and states outright that no experiments have
  been run yet. Given that the project's *source materials* contained detection
  numbers labelled "simulated" in one place and presented as real in another,
  this refusal to carry unsupported numbers forward is the right call and should
  be preserved.

**Concerns.**
- Baseline reproductions rely on third-party code (correctly, rather than
  shipping unvetted reimplementations) — pin exact commits/versions for those in
  the camera-ready.
- The GFLOPs figure via `thop` cannot see custom CUDA kernels; the paper notes
  this, but state the measurement method precisely.

**Required revisions.** Pin baseline implementation versions; keep the
placeholder discipline until real numbers exist; add a data/version appendix.

**Recommendation:** 5 (accept) on methodology/repro; overall gated by results.

---

## Panel synthesis

| Reviewer | Focus | Now | Achievable |
|----------|-------|-----|-----------|
| R1 | Steganalysis | 3 | 4–5 |
| R2 | ML | 3–4 | 4–5 |
| R3 | CV / SSM | 4 | 4–5 |
| R4 | Theory | 4 | 4–5 |
| R5 | Reproducibility | 5 | 5 |

**Consensus.** The method, framing, and engineering are sound-to-strong and the
reproducibility is a standout. The paper is **not acceptable in its current
state solely because the experiments have not been run.** The path to acceptance
is unambiguous and entirely in the authors' hands:

1. Run the full payload sweep on a standard cover set with matched stego.
2. Compare against SRNet + at least one recent baseline + an attention control,
   behind the shared harness.
3. Fill the ablation, cross-dataset, and efficiency tables from run artifacts.
4. Report multiple-seed error bars and the cover-vs-stego moment figure.
5. Pin baseline versions; keep every unfilled number a placeholder until real.

None of these require new methods — only execution on the target GPU, which the
implementation and smoke test are built to support.
