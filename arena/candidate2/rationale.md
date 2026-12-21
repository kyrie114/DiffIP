# Rationale — LLMIP Method Section + Pipeline Figure

Deliverables: `method.tex`, `flow_diagram.tex` (saved in `arena/candidate2/`).

---

## 1. Sectioning strategy: why "data flow" instead of "components"

### Alternatives considered

| Option | Shape | Why not (or why yes) |
|---|---|---|
| **A. GMFIP clone** — Overview → A. Generator Training → B. Fingerprint Acquisition → C. Classifier Training → D. Copyright Verification | Training-stage / actor-oriented | Rejected. GMFIP has an explicit generator + classifier that must be *trained*; LLMIP is parameter-free geometry. Inventing "training" subsections would force fake module names (a "probe trainer", a "score classifier") that do not exist in the code. |
| **B. Component-oriented** — Probing Module / Feature Extractor / Alignment Module / Decision Module | Software-architecture boxes | Rejected per the brief ("按数据流而非组件分节"). Component framing invites abstractions that are not in the pipeline and makes each subsection read like a class docstring. |
| **C. Problem-oriented** — Why clean states fail / Why Jacobians work / How we compare Jacobians | Motivation → insight → method | Rejected as the *primary* structure: it buries the six reproducible steps inside prose, and the brief demands step-name-identical section titles. Kept as the narrative of the Overview instead. |
| **D. Data-flow (chosen)** — one subsection per state transition of the fingerprint tensor | Tensor in → operator → tensor out | **Chosen.** Each of the six step names is already a *verb phrase describing an operation on data* (Probing / Extraction / Projection / Alignment / Scoring / Calibration), so a data-flow reading is native. The chain in Eq. (3) of `method.tex` (`(x, σε) → ΔH → Z → (R,S) → (ρ, Δp) → decision`) is the section map. |

### How "data flow" is made concrete in the prose

Every subsection opens with an explicit **Data in / data out** paragraph before
motivation or design. The reader can always answer "what tensor do I hold
after this step?" without reading the math. The Overview states the full
artifact chain in one numbered equation (Eq. 3) and the figure caption
repeats it as three phases (material → normalization → decision).

### Section titles must equal flow-chart step names

Verified byte-for-byte (the reason for the `⚠ do not rename` discipline):

| # | Step name (flow_diagram.tex) | \subsection title (method.tex) |
|---|---|---|
| 1 | Paired Perturbation Probing | `\subsection{Paired Perturbation Probing}` |
| 2 | Residual Extraction | `\subsection{Residual Extraction}` |
| 3 | PCA Projection | `\subsection{PCA Projection}` |
| 4 | ALS Procrustes Alignment | `\subsection{ALS Procrustes Alignment}` |
| 5 | Similarity Scoring | `\subsection{Similarity Scoring}` |
| 6 | Open-Set Calibration | `\subsection{Open-Set Calibration}` |

No extra "camouflage / robustness to disguised code" subsection exists. A
short "Remark on the role of S" paragraph lives *inside* Similarity Scoring as
a comment, not as a section.

---

## 2. Flow diagram: visual-layout alternatives

Reference point: the AttnDiff-style figure is a **horizontal**, 5-step,
colored-band strip. The brief asks for a different visual layout, so:

| Option | Layout | Outcome |
|---|---|---|
| **Horizontal 5-band strip** (AttnDiff clone) | left → right | Rejected — that is exactly what we must not do. |
| **2×3 grid** | two rows of three | Rejected: 6 steps in a grid hides the *linear* data dependency; readers start scanning in arbitrary order. |
| **Serpentine (boustrophedon)** | row 1 L→R, row 2 R→L | Rejected: arrows double back and read direction is ambiguous. |
| **Vertical spine + right-hand artifact pills (chosen)** | top → bottom | **Chosen.** One column for operations, one column for what the step emits. The figure can be dropped into a single-column or two-column paper as a tall side figure. |

### Visual spec of the shipped figure (for any redraw)

* **Orientation**: vertical, top → bottom. Total height ≈ 15.5 TikZ units, width ≈ 15 units.
* **Step bands** (6): `rounded corners=8pt`, 8.6 cm wide × 1.55 cm tall, each in its own hue:
  1. steel blue `#4C78A8`
  2. teal `#72B7B2`
  3. green `#54A24B`
  4. orange `#F58518`
  5. brick red `#E45756`
  6. plum `#B279A2`
* **Number badges**: filled circles, white bold numerals 1–6, pinned to the left edge of each band (x = −5.05).
* **Data pills** (right, x = 6.15): same hue at 8 % fill, `footnotesize`, label `artifact` + the tensor name.
* **Phase braces** (far left): rotated `\textsc` labels
  `FINGERPRINT MATERIAL` (steps 1–2) → `GEOMETRIC NORMALIZATION` (steps 3–4) → `DECISION PROTOCOL` (steps 5–6).
  This grouping is *role-based*, not component-based, consistent with the sectioning choice.
* **Arrows**: `-{Stealth}`, 1.15 pt, dark slate `#455A64`, one vertical spine
  `in → s1 → … → s6 → decision`.
* **Loop arrow** (right edge, dashed plum): step 6 back to the **query input
  node** at the top, annotated "20 direction sets · reseeded probes · loop
  within a seed". Routed at x = 9.35 (clear of the pill column, whose right
  edge is x ≈ 7.9) and entering the input node from the right at y = 13.55,
  so it crosses no pill. This is the only non-linear edge and is drawn
  differently on purpose. Targeting the *input* node rather than step 1 is
  deliberate: reseeding the direction sets means issuing fresh queries, which
  is exactly what the input node stands for.
* **Top node** (grey): query setting (`M_vic`, `M_sus`, layer ℓ, σ, n).
* **Bottom node** (dark slate): open-set decision with explicit reject option.

Compilation: `pdflatex flow_diagram.tex` produces a standalone PDF. Inside a
paper, delete the `standalone` preamble and `\begin{document}` and
`\input{flow_diagram}` where `Fig.~\ref{fig:pipeline}` is referenced (the
method.tex figure environment already contains the hook).

---

## 3. Technical interpretations (flagged, need author confirmation)

The brief gave bullet-point method facts, not a spec. The following were
*inferred*; each is marked `⚠ interpreted as` and should be checked against
the real implementation before submission.

1. **⚠ interpreted as — where the Gaussian perturbation is applied.**
   Written as noise added to the *input embedding sequence* of the prompt
   (`x_p + σε`, Eq. 7 in method.tex), since the prompt is discrete and cannot
   be perturbed in token space. If the code instead perturbs a hidden state or
   the noise is applied per-token with a different shape, revise Eq. 7 and the
   `ε` shape in Overview.

2. **⚠ interpreted as — PCA is per-prompt, per-model, k = 8.**
   `V_p^{(m)} ∈ R^{d_m×8}` computed from the SVD of that prompt's residual
   cloud, so that two models with `d_vic ≠ d_sus` both land in `R^8`
   (Eqs. 12–13). If the real pipeline uses one *shared* PCA basis fitted on
   pooled residuals, Eqs. 12–13 change and the "basis identifiability" remark
   must be rewritten.

3. **⚠ interpreted as — ALS Procrustes objective.**
   `min_{R∈O(k), S diagonal+} Σ_p ‖Z_p^{(vic)} R S − Z_p^{(sus)}‖_F^2`
   (Eq. 14), right-multiply convention, positive diagonal enforced by a floor
   `ε_s`. If the code fits `S` on the left (`S Z R`), swap the multiplication
   order in Eqs. 14–16.

4. **⚠ interpreted as — the two estimators.**
   `ρ_p = exp(−r_p²)` (raw, relative residual w.r.t. the suspect's energy) and
   `ρ_p^{norm}` (mismatch normalized by the geometric mean of both cloud
   energies, hence scale-invariant). Eqs. 17–18. If the implementation's
   `S` and `S^{norm}` are defined from the fitted diagonal of `S^⋆` instead,
   replace Eqs. 17–18 with those definitions — the *names* stay identical.

5. **⚠ interpreted as — same-prompt anchor interval Δ_p.**
   Written as `ρ_p − mean_{q≠p} ρ_{p→q}`, i.e. the gap between the true
   prompt alignment and a cross-prompt baseline (Eq. 19). If Δ_p is instead a
   within-prompt interval across the 20 direction sets (e.g. IQR), rewrite
   Eq. 19 and the sentence that motivates it.

6. **⚠ interpreted as — "20 方向协议".**
   Written as 20 independent noise-direction *batches* per seed per model pair,
   summarized by median + IQR, with an IQR-based refusal clause in the decision
   rule (Eqs. 20–22). If "20 directions" means 20 fixed unit vectors in the
   8-dim subspace or 20 prompts, the content of Eq. 20 must change; the
   *section name* stays `Open-Set Calibration` regardless.

7. **Layer ℓ, σ = 2e-3, n = 128, k = 8, seeds 0 / 1–2, FAR α = 10⁻²** are
   taken directly from the brief and written as fixed constants. Only
   `α`, `κ`, `τ` are calibrated; everything else is frozen before calibration
   (stated at the end of §6).

---

## 4. Writing-process notes

* **Equation numbering & cross-refs.** Every display equation has
  `\label{eq:…}` and is referenced with `\eqref{}` at least once. Labels are
  semantic (`eq:residual`, `eq:procrustes`, `eq:decision`) so renumbering
  during revision is safe. Verified list:
  `eq:hypotheses, eq:dataflow, eq:probe-pair, eq:taylor, eq:residual,
  eq:residual-matrix, eq:pca-basis, eq:pca-projection, eq:procrustes,
  eq:als-r-svd, eq:als-s, eq:residual-relative, eq:rho-raw, eq:rho-norm,
  eq:anchor-gap, eq:seed-split, eq:direction-scores, eq:discriminant,
  eq:decision`.
* **No `\cite` anywhere**, per the brief; bibliography is deferred.
* **No fabricated numbers.** The only quantitative claims are the
  hyperparameters given in the brief (`σ`, `n`, `k`, seeds, 20 directions).
  Ablation-style claims ("5–10 sweeps suffice", "rapid spectral decay") are
  phrased as design rationale, not as measured results; if they are to become
  empirical claims they need a table in Experiments.
* **Terminology lock-in** used consistently across both files: *residual
  cloud*, *coordinate matrix*, *anchor gap*, *direction set*, *open-set
  decision*, *victim / suspect model*. No synonym swapping.
* **Each module follows the skill's triad** (design / motivation / advantage)
  but the *order inside each subsection* is data-flow first: `Data in /
  data out → Design → Why → Cost/remark`, so the reader tracks tensors before
  motivations.
* **Figure is content, not decoration**: the figure caption states the
  3-phase grouping and names every artifact pill; the Overview equation
  `eq:dataflow` is literally the caption in algebraic form.

---

## 5. Residual risk / open items for the parent agent

1. Confirm the seven `⚠ interpreted as` items above against the code before
   the Method is frozen. Items 1 and 6 are the most likely to be wrong.
2. The figure currently lives as a standalone TikZ file. If the main paper
   already loads `tikz` with other libraries, there may be a
   `\usetikzlibrary` clash on `arrows.meta` / `shadows`; merge carefully.
3. `drop shadow` in `flow_diagram.tex` requires `tikz` shadows support
   (standard in modern PGF); if an older TeX distribution chokes, delete the
   `drop shadow={...}` key from `stepbox/.style`.
4. Equation count is 22 displays — long for a Method section at TIFS/NeurIPS
   page budgets. If space is tight, Eqs. 5 (`eq:residual-matrix`), 11
   (`eq:als-r-svd`), and 20 (`eq:direction-scores`) can be inlined into prose
   without losing the cross-reference chain.
5. Double-blind: the file contains no author names, URLs, or acknowledgments.
