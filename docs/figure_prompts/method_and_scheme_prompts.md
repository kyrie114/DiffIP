# DiffIP-LLM Method & Scheme Figure Prompts (`/happy-figure-skill`)

- **Manuscript**: `paper_overleaf/main.tex` — *DiffIP-LLM: Protecting Large Language Model Intellectual Property via Paired Perturbation Geometry* (IEEE TIFS)
- **Content Community**: IEEE Security & Information Forensics / NeurIPS ML Method
- **Visual Treatment**: Strict Conference/Journal Paper Figure + Advisor GMFIP Reference Style Patch
- **Model Adaptation**: `gpt-image-2` / strong text-rendering model friendly (controlled concise English labels; minimal-text variant can be derived if needed)

---

## 参考图风格补充（模式 B：参考图风格补丁）

### 可迁移风格摘要
1. **导师参考图 Fig. 1（两阶段框架）**：上下双矩形边框分区，上栏从左到右展示离线生成/提取，下栏从右到左展示在线验证；标题稳妥置于上栏右下角与下栏左下角；网络结构采用柔和马卡龙圆节点（浅橙输入、浅蓝隐层、浅绿输出）配细箭头。
2. **导师参考图 Fig. 2（四阶段方案主图）**：宽幅单行水平线性流水线，顶部用 4 个干净平直括号标注四大阶段，下方 8 个极简高对比线性图标按等距水平排列并由细实线箭头串联，配色克制（深海军蓝为主、少量青/橙点缀），纯白背景利于黑白打印。
3. **流形与切空间参考图（Method 原理图 1）**：左宏观流形网格 → 虚线放大投影线 → 右局部切平面与微扰点云的左右宏微观放大结构；纯白背景、极简三维坐标轴、淡蓝曲面网格、暖琥珀半透明切平面与翠绿/珊瑚红矢量高亮。
4. **导师参考图 Fig. 3（机制对比原理图 2）**：同尺度浅灰圆角卡片并排对比，利用浅鹅黄红边椭圆标出核心有效区域，底部居中放置统一紧凑圆角图例栏，对比鲜明、零多余装饰。

### 不应复制的内容
- 不得复制参考图中的帆船图片、`"Car"` 类别标签、`"Trigger set"` 触发集、GMFIP 生成器/过滤器/购物篮/骷髅报告图标，以及分类器决策边界虚线与 `"pirated model / non-robust fingerprint samples"` 文案。
- 不得编造实验数值、假曲线、额外公式或水印。

---

## 图 1：方案图 1 — 两阶段版权保护概念框架图（对应论文 Section II `fig:background_framework`，参考导师 Fig. 1）

### 最终绘图提示词

```text
Generate a professional academic architecture diagram for an IEEE Transactions on Information Forensics and Security (IEEE TIFS) and NeurIPS-style machine learning security paper, using a Strict Conference Paper Figure visual treatment with a clean white background, crisp thin dark outlines, soft low-saturation scientific pastel fills, and strictly 2D flat vector schematics.

LAYOUT CONFIGURATION:
- Selected Layout: Stacked Dual-Row Alternating Flow (top container flows left-to-right; bottom container flows right-to-left) following a clean two-box conceptual pipeline structure.
- Content Community: IEEE Security / NeurIPS ML Method.
- Visual Treatment: Strict Conference Paper Figure on pure white canvas, no heavy 3D, no drop shadows, no glossy effects, no decorative icons.
- Color Palette: Clean white background, charcoal outlines (#1F2937), soft peach input nodes (#FDE2CF), pale ice-blue hidden nodes (#DCEAF7), soft sage-green output nodes (#D9EFE2), soft warm-amber tangent-plane accent (#FDECC8 with #B45309 border), and muted slate-blue dashed reference pill (#EEF2F7).

ZONE 1: TOP RECTANGULAR PANEL (LEFT-TO-RIGHT FLOW)
- Container: Full-width sharp-cornered white rectangle with thin solid charcoal border. Place bold label "Fingerprint Generation" aligned neatly at the bottom-right corner inside this panel.
- Visual Structure (arranged horizontally left to right):
  1. Left: A stack of three overlapping rectangular document cards with dashed dark borders containing horizontal gray text lines and tiny colored perturbation dots at the bottom, labeled underneath "Prompt + Paired Noise".
  2. Center: A crisp schematic feedforward/residual neural network graph with 3 soft peach input circles, two columns of 4 pale ice-blue hidden circles linked by a subtle dashed gray residual skip arc at the top, and 3 soft sage-green output circles connected by thin dark directed edges, labeled underneath "Source LLM M_s".
  3. Right: A clean rounded-rectangle container with solid charcoal border, titled at top "Fingerprint Archive", containing two side-by-side internal sub-icons separated by a crisp "+" symbol: on the left, a small dashed pale-blue document card with colored dots labeled "Paired Seed s"; on the right, a stack of three thin sage-green square layers bearing a tilted amber-bordered 2D parallelogram plane with paired dots labeled "Local Subspace Y_ℓ".

ZONE 2: BOTTOM RECTANGULAR PANEL (RIGHT-TO-LEFT FLOW)
- Container: Identical full-width sharp-cornered white rectangle directly below Zone 1 with a narrow clean white gap between them. Place bold label "Copyright Verification" aligned neatly at the bottom-left corner inside this panel.
- Visual Structure (arranged horizontally right to left):
  1. Far Right: A stack of three overlapping dashed-border document cards with text lines and tiny colored perturbation dots matching Zone 1, labeled underneath "Paired Input Probe".
  2. Center-Right: A clean schematic neural network graph matching Zone 1's style, oriented right-to-left (peach input circles on the right, two columns of pale ice-blue hidden circles with a top dashed skip arc in the middle, sage-green output circles on the left), labeled underneath "Suspect LLM M̂".
  3. Center-Left: A clean rounded-rectangle alignment module labeled underneath "ALS Alignment & Calibration", showing a solid amber-bordered parallelogram overlapped closely by a dashed teal-green aligned parallelogram with a small curved rotation arrow and matched dots inside. Directly above this alignment module sits a small dashed-border pale-blue rounded box labeled "Source Y_ℓ & Anchor R_neg" with a short downward arrow entering the alignment module.
  4. Far Left: A crisp minimalist flat vector golden-amber shield icon with a clean white keyhole silhouette in the center, labeled underneath "Verify Ownership".

CONNECTIONS:
1. In Zone 1, a crisp black horizontal arrow points right from "Prompt + Paired Noise" to "Source LLM M_s", and a second horizontal arrow points right from "Source LLM M_s" to "Fingerprint Archive".
2. In Zone 2, a crisp black horizontal arrow points left from "Paired Input Probe" to "Suspect LLM M̂", a second horizontal arrow points left from "Suspect LLM M̂" to "ALS Alignment & Calibration", a short vertical dashed arrow points down from "Source Y_ℓ & Anchor R_neg" into "ALS Alignment & Calibration", and a final horizontal arrow points left from "ALS Alignment & Calibration" to "Verify Ownership".

Critical text constraints:
All visible text in the figure must use only the following exact labels:
1. "Fingerprint Generation"
2. "Prompt + Paired Noise"
3. "Source LLM M_s"
4. "Fingerprint Archive"
5. "Paired Seed s"
6. "Local Subspace Y_ℓ"
7. "Copyright Verification"
8. "Paired Input Probe"
9. "Suspect LLM M̂"
10. "Source Y_ℓ & Anchor R_neg"
11. "ALS Alignment & Calibration"
12. "Verify Ownership"
13. "+"

Do not render any title, legend, paragraph, footnote, random text, or structural field outside this list. Internal layout headings such as "ZONE", "LAYOUT CONFIGURATION", "CONNECTIONS", or "Container" are structural instructions only and must not appear as visible text inside the rendered figure unless explicitly included in the visible-text list above.

Strictly follow the specified scientific structure. Do not add, remove, merge, reorder, or reinterpret any scientific module. Do not invent quantitative data, values, curves, legends, color bars, equations, experimental results, or measurement labels. No marketing poster style, no decorative icons, no watermark.
```

---

## 图 2：方案图 2 — 四阶段方法总览图（对应论文 Section III `fig:method_overview`，参考导师 Fig. 2）

### 最终绘图提示词

```text
Generate a wide panoramic academic method pipeline diagram for an IEEE Transactions on Information Forensics and Security (IEEE TIFS) and NeurIPS-style machine learning paper, using a Strict Conference Paper Figure visual treatment on a pure white background with crisp 2D flat vector line art, clean modular icons, and print-ready visual clarity.

LAYOUT CONFIGURATION:
- Selected Layout: Wide Single-Row Linear Pipeline partitioned into 4 equal-rhythm stages using 4 thin horizontal top square brackets, containing 8 aligned minimalist vector step diagrams (2 per stage) connected left-to-right by uniform horizontal arrows.
- Content Community: IEEE Security / NeurIPS ML Method.
- Visual Treatment: Strict Conference Paper Figure — pure white canvas, razor-sharp thin vector strokes, muted scientific color coding (deep navy #1B4F72 for Stage 1, forest teal #0E7452 for Stage 2, warm bronze-amber #B45309 for Stage 3, charcoal-slate #1F2937 with muted emerald/crimson accents for Stage 4), zero heavy 3D, zero shadows, zero glossy gradients.
- Composition Logic: Generous horizontal breathing room; all 8 icons share identical visual height and vertical centerline; each icon has a concise bold primary label and one compact technical subtitle aligned cleanly underneath.

ZONE 1: STAGE 1 TOP BRACKET — "1. Paired Perturbation Probing"
- Container: Clean deep-navy horizontal square bracket spanning Steps 1–2 above the icons.
- Visual Structure:
  - Step 1 Icon: A crisp teal-tinted Gaussian bell curve with small sample dots along its curve sitting directly above a horizontal segmented 5-cell token embedding vector bar. Label below: "Paired Micro-Noise" and subtitle "σ = 2×10⁻³, N = 128".
  - Step 2 Icon: Three compact horizontally stacked rounded pills linked on the left by a clean branching bracket: top pill pale slate-blue labeled "Victim M_s", middle pill pale amber labeled "Suspect M̂", bottom pill pale rose labeled "Anchor R_neg". Label below: "Forward Query" and subtitle "inputs_embeds".

ZONE 2: STAGE 2 TOP BRACKET — "2. Sparse Subspace Acquisition"
- Container: Clean forest-teal horizontal square bracket spanning Steps 3–4 above the icons.
- Visual Structure:
  - Step 3 Icon: A vertical stack of thin horizontal Transformer decoder layers in light gray with 4 evenly spaced layers highlighted in pale teal-green, with thin horizontal lines converging rightward into a slim vertical pale-blue mean-pooling bar. Label below: "even4 Mean-Pool" and subtitle "K = 4 Blocks".
  - Step 4 Icon: A tall vertical rectangular feature matrix tapering rightward through a clean pale-mint trapezoidal projection block labeled "SVD" into a compact stack of three thin overlapping square matrices labeled "d = 8". Label below: "Shared PCA-8" and subtitle "Z_{p,ℓ} ∈ ℝ^{128×8}".

ZONE 3: STAGE 3 TOP BRACKET — "3. Closed-Form ALS Reversion"
- Container: Clean warm-bronze horizontal square bracket spanning Steps 5–6 above the icons.
- Visual Structure:
  - Step 5 Icon: A minimalist 2D L-shaped coordinate axis showing a dashed gray tilted parallelogram rotated and scaled by a small curved teal arrow to align onto a solid amber-bordered pale-mint parallelogram containing 3 dark navy aligned dots. Label below: "Closed-Form ALS" and subtitle "Q_ℓ ∈ O(d), S_ℓ".
  - Step 6 Icon: A minimalist L-shaped residual bar schematic showing 4 pairs of slim bars (very short teal bars beside tall muted-crimson bars capped at a thin horizontal dotted line labeled "1 − R_ℓ² ≈ 1"). Label below: "Normalized Residual" and subtitle "1 − R_ℓ² → S_p".

ZONE 4: STAGE 4 TOP BRACKET — "4. Relative Anchor Calibration"
- Container: Clean charcoal horizontal square bracket spanning Steps 7–8 above the icons.
- Visual Structure:
  - Step 7 Icon: A minimalist L-shaped curve plot containing two smooth parallel undulating curves—an upper solid teal curve and a lower dashed crimson curve—with a crisp vertical double-headed arrow between them labeled "Δ_p". Label below: "Anchor Calibration" and subtitle "Δ_p = S_p(M̂) − S_p(R_neg)".
  - Step 8 Icon: A clean rounded white decision box divided down the middle by a vertical dashed threshold line labeled "τ_0" at the top; left half shaded pale rose with 3 crimson dots labeled "Indep.", right half shaded pale mint with 3 teal dots labeled "Derived". Label below: "Ownership Decision" and subtitle "Δ_p ≥ τ_0".

CONNECTIONS:
1. Seven identical crisp solid dark horizontal arrows connect Step 1 → Step 2 → Step 3 → Step 4 → Step 5 → Step 6 → Step 7 → Step 8 sequentially along the horizontal centerline.

Critical text constraints:
All visible text in the figure must use only the following exact labels:
1. "1. Paired Perturbation Probing"
2. "2. Sparse Subspace Acquisition"
3. "3. Closed-Form ALS Reversion"
4. "4. Relative Anchor Calibration"
5. "Paired Micro-Noise"
6. "σ = 2×10⁻³, N = 128"
7. "Victim M_s"
8. "Suspect M̂"
9. "Anchor R_neg"
10. "Forward Query"
11. "inputs_embeds"
12. "even4 Mean-Pool"
13. "K = 4 Blocks"
14. "SVD"
15. "d = 8"
16. "Shared PCA-8"
17. "Z_{p,ℓ} ∈ ℝ^{128×8}"
18. "Closed-Form ALS"
19. "Q_ℓ ∈ O(d), S_ℓ"
20. "1 − R_ℓ² ≈ 1"
21. "Normalized Residual"
22. "1 − R_ℓ² → S_p"
23. "Δ_p"
24. "Anchor Calibration"
25. "Δ_p = S_p(M̂) − S_p(R_neg)"
26. "τ_0"
27. "Indep."
28. "Derived"
29. "Ownership Decision"
30. "Δ_p ≥ τ_0"

Do not render any title, legend, paragraph, footnote, random text, or structural field outside this list. Internal layout headings such as "ZONE", "LAYOUT CONFIGURATION", "CONNECTIONS", or "Container" are structural instructions only and must not appear as visible text inside the rendered figure unless explicitly included in the visible-text list above.

Strictly follow the specified scientific structure. Do not add, remove, merge, reorder, or reinterpret any scientific module. Do not invent quantitative data, values, curves, legends, color bars, equations, experimental results, or measurement labels. No marketing poster style, no decorative icons, no watermark.
```

---

## 图 3：原理图 1 — 局部微分探测与流形切空间 Jacobian 原理图（对应论文 Section III-A `fig:manifold_jacobian`）

### 最终绘图提示词

```text
Generate a clean, publication-grade mathematical geometry schematic for an IEEE TIFS and NeurIPS machine learning paper, using a Strict Conference Paper Figure visual treatment on a pure white background with crisp vector mesh lines, clean mathematical serif-italic symbols, and subtle translucent geometric planes.

LAYOUT CONFIGURATION:
- Selected Layout: Macro-to-Micro Horizontal Zoom Schematic (two side-by-side 3D mathematical panels linked by two dashed projection zoom rays).
- Content Community: NeurIPS / ICML Representation Geometry & IEEE Security.
- Visual Treatment: Strict Conference Paper Figure — pure white canvas, thin dark axes, pale ice-blue wireframe surface mesh, soft translucent warm-amber tangent hyperplane, emerald-teal micro-perturbation cloud, crimson anchor dot and coral-red Jacobian vector. Zero boxes, zero clutter, zero photorealistic shading, zero drop shadows.
- Color Palette: Pure white canvas, soft slate-blue surface mesh (#D8E6F3 fill with #6B8BA4 fine grid lines), translucent warm-amber tangent plane (#FDE68A at 45% opacity with #D97706 crisp border), crimson anchor dot (#C0392B), coral-red Jacobian vector (#D94E3B), and emerald-teal perturbation dots and dashed circles (#117A65).

ZONE 1: LEFT PANEL — "(a) Global Output Manifold f(X)"
- Container: Open white space framed by minimalist thin black 3D-projected orthogonal axes originating at the bottom-left with crisp arrowheads. Axis labels "X_1" and "X_2" sit cleanly beside the two horizontal axes.
- Visual Structure:
  - A smooth, gently undulating 3D curved surface representing a global LLM representation manifold, rendered in soft translucent ice-blue with neat thin curved wireframe grid lines, labeled near its upper crest "f(X)".
  - Near the smooth central peak of the surface sits a single bright crimson anchor point labeled "E_p", surrounded by a small black dashed square zoom patch lying on the surface around "E_p".
- Panel Caption Below: "(a) Global Output Manifold f(X)".

ZONE 2: RIGHT PANEL — "(b) Local Tangent Space T_{E_p}M & Jacobian J(E_p)"
- Container: Open white space framed by matching minimalist thin black 3D-projected axes on the right.
- Visual Structure:
  - A magnified gently curved fragment of the same soft pale-blue wireframe manifold surface floating in the middle of the frame.
  - Resting strictly tangent to the surface at the central crimson point "E_p" is a crisp flat translucent warm-amber parallelogram representing the local tangent hyperplane, labeled at the top edge "T_{E_p}M" with a tiny thin brown pointer tick.
  - Directly beneath the curved surface patch, a neat dashed emerald-green horizontal ellipse encloses a circular isotropic scatter of small translucent teal dots representing input-embedding Gaussian noise, labeled beside it "ε_j ~ N(0, σ²I)" and "σ = 2×10⁻³". A faint vertical dashed projection line connects the center of this lower input noise cloud straight up to "E_p" on the tangent plane.
  - On the warm-amber tangent plane around "E_p", an elliptical cluster of crisp emerald-teal dots inside a dashed emerald ellipse represents the mapped local hidden-state displacements. Originating from "E_p" along the tangent plane are two crisp vectors: a bold coral-red arrow pointing along the dominant tangent direction labeled "J(E_p)", and a clean emerald-teal displacement arrow pointing to an edge sample labeled "J(E_p)ε_j".
- Panel Caption Below: "(b) Local Tangent Space T_{E_p}M & Jacobian J(E_p)".

CONNECTIONS:
1. Two straight thin dashed dark-gray zoom projection lines extend cleanly from the upper and lower corners of the dashed square patch around "E_p" in Zone 1 rightward to the top and bottom borders of the magnified local neighborhood in Zone 2.

Critical text constraints:
All visible text in the figure must use only the following exact labels:
1. "f(X)"
2. "E_p"
3. "X_1"
4. "X_2"
5. "(a) Global Output Manifold f(X)"
6. "T_{E_p}M"
7. "J(E_p)"
8. "J(E_p)ε_j"
9. "ε_j ~ N(0, σ²I)"
10. "σ = 2×10⁻³"
11. "(b) Local Tangent Space T_{E_p}M & Jacobian J(E_p)"

Do not render any title, legend, paragraph, footnote, random text, or structural field outside this list. Internal layout headings such as "ZONE", "LAYOUT CONFIGURATION", "CONNECTIONS", or "Container" are structural instructions only and must not appear as visible text inside the rendered figure unless explicitly included in the visible-text list above.

Strictly follow the specified scientific structure. Do not add, remove, merge, reorder, or reinterpret any scientific module. Do not invent quantitative data, values, curves, legends, color bars, equations, experimental results, or measurement labels. No marketing poster style, no decorative icons, no watermark.
```

---

## 图 4：原理图 2 — 闭式 ALS 子空间对齐三态机理图（对应论文 Section III-B `fig:subspace_mechanism`，参考导师 Fig. 3 对比布局）

### 最终绘图提示词

```text
Generate a publication-grade three-panel comparative geometric mechanism diagram for an IEEE Transactions on Information Forensics and Security (IEEE TIFS) and NeurIPS machine learning paper, using a Strict Conference Paper Figure visual treatment with clean side-by-side rounded comparison cards and a single centered bottom legend bar.

LAYOUT CONFIGURATION:
- Selected Layout: Three-Panel Horizontal Comparative Layout — three equal-width pale warm-gray rounded cards placed side by side with equal spacing, plus one compact white rounded legend bar centered horizontally beneath all three cards.
- Content Community: IEEE Security / NeurIPS Representation Alignment Mechanism.
- Visual Treatment: Strict Conference Paper Figure — pure white outer canvas, very soft pale gray-blue card backgrounds (#F7F9FC) with thin crisp borders (#CBD5E1), uniform 3D oblique viewing perspective across all three panels, minimal thin dark mini-axes (z_1, z_2, z_3) in the bottom-left corner of each card, zero heavy shadows, zero decorative icons.
- Color Palette: Pale slate-blue victim subspace plane (#EBF3FA with #4A6FA5 outline), soft cream-yellow key victim subspace oval (#FEF3C7 with warm terracotta outline #C27803), translucent mint-green aligned derived plane (#D1FAE5 with #0E7452 outline), translucent pale-coral incompatible/collapsed plane (#FEE2E2 with #C0392B outline), deep navy circle markers (#1B4F72), emerald triangle markers (#0E7452), and crimson cross markers (#C0392B).

ZONE 1: LEFT CARD — "(a) Derived Model M̂_der"
- Container: Rounded pale-gray card with bold title "(a) Derived Model M̂_der" centered above the card and minimal 3D mini-axes labeled "z_1", "z_2", "z_3" at bottom-left.
- Visual Structure:
  - A tilted pale slate-blue victim subspace parallelogram containing a smooth cream-yellow oval with warm terracotta border. Inside the oval sit five crisp dark-blue circular probe points numbered "1", "2", "3", "4", "5".
  - A faint dashed gray parallelogram (slightly rotated and anisotropically stretched relative to the victim plane) is mapped via a single clean curved warm-amber transformation arrow labeled "ALS: Q_ℓ, S_ℓ" onto a translucent mint-green aligned parallelogram lying cleanly on top of the victim plane.
  - Inside the oval, five emerald-green triangle markers sit nearly coincident 1-to-1 with the five dark-blue circles "1"–"5", illustrating tight paired alignment.
  - A clean thin green-bordered rectangular pill centered near the bottom of the card contains "1-to-1 Aligned: 1 − R_ℓ² ≪ 1".

ZONE 2: MIDDLE CARD — "(b) Independent Model M̂_ind"
- Container: Identical rounded pale-gray card with bold title "(b) Independent Model M̂_ind" centered above and identical mini-axes "z_1", "z_2", "z_3" at bottom-left.
- Visual Structure:
  - The exact same pale slate-blue victim subspace parallelogram, cream-yellow oval, and five dark-blue circular probe points "1"–"5".
  - Slicing obliquely at a steep incompatible angle across the victim plane along a thin crimson intersection line is a translucent pale-coral parallelogram representing the independent model's incompatible tangent subspace.
  - Five crimson cross markers numbered "1'", "2'", "3'", "4'", "5'" lie on this tilted coral plane well above and below the victim plane, with crisp vertical dotted crimson residual drop lines projecting perpendicularly from each cross marker down/up onto small muted-red projection dots on the victim plane.
  - A clean thin coral-bordered rectangular pill centered near the bottom of the card contains "Orthogonal Residual: 1 − R_ℓ² ≈ 0.96".

ZONE 3: RIGHT CARD — "(c) Scrambled Pairing"
- Container: Identical rounded pale-gray card with bold title "(c) Scrambled Pairing" centered above and identical mini-axes "z_1", "z_2", "z_3" at bottom-left.
- Visual Structure:
  - The exact same pale slate-blue victim subspace parallelogram, cream-yellow oval, and five dark-blue circular probe points "1"–"5" around the oval perimeter.
  - Near the center of the cream-yellow oval sits a small shrunken dashed pale-coral inner ellipse containing five clustered crimson cross markers labeled "π(1)", "π(2)", "π(3)", "π(4)", "π(5)", depicting ALS center-shrinkage toward the origin when cross-covariance vanishes under broken sample correspondence.
  - Crisp dashed crimson mismatch chords connect each outer dark-blue circle "1"–"5" to its scrambled inner cross marker "π(1)"–"π(5)".
  - A clean thin coral-bordered rectangular pill centered near the bottom of the card contains "Center Shrinkage: 1 − R_ℓ² ≈ 0.94".

ZONE 4: UNIFIED BOTTOM LEGEND BAR
- Container: Single horizontal white rounded rectangle with thin gray border centered beneath Zones 1–3.
- Visual Structure: Two neat rows of compact geometric legend keys matching the exact colors and marker shapes used in the three panels:
  - Row 1: Cream-yellow rectangle "Victim Key Subspace", Mint-green rectangle "Aligned Derived Plane", Pale-coral rectangle "Incompatible / Collapsed Plane".
  - Row 2: Dark-blue circle "Victim Probes y_j", Emerald triangle "Aligned Derived Q_ℓS_ℓx_j", Crimson cross "Independent / Unpaired x'_j", Crimson dotted line "Residual 1 − R_ℓ²".

CONNECTIONS:
1. Keep identical geometric scale, plane orientation, and oval position across Zones 1, 2, and 3 so visual comparison across the three regimes is immediate and unambiguous.

Critical text constraints:
All visible text in the figure must use only the following exact labels:
1. "(a) Derived Model M̂_der"
2. "(b) Independent Model M̂_ind"
3. "(c) Scrambled Pairing"
4. "ALS: Q_ℓ, S_ℓ"
5. "1", "2", "3", "4", "5"
6. "1'", "2'", "3'", "4'", "5'"
7. "π(1)", "π(2)", "π(3)", "π(4)", "π(5)"
8. "z_1", "z_2", "z_3"
9. "1-to-1 Aligned: 1 − R_ℓ² ≪ 1"
10. "Orthogonal Residual: 1 − R_ℓ² ≈ 0.96"
11. "Center Shrinkage: 1 − R_ℓ² ≈ 0.94"
12. "Victim Key Subspace"
13. "Aligned Derived Plane"
14. "Incompatible / Collapsed Plane"
15. "Victim Probes y_j"
16. "Aligned Derived Q_ℓS_ℓx_j"
17. "Independent / Unpaired x'_j"
18. "Residual 1 − R_ℓ²"

Do not render any title, legend, paragraph, footnote, random text, or structural field outside this list. Internal layout headings such as "ZONE", "LAYOUT CONFIGURATION", "CONNECTIONS", or "Container" are structural instructions only and must not appear as visible text inside the rendered figure unless explicitly included in the visible-text list above.

Strictly follow the specified scientific structure. Do not add, remove, merge, reorder, or reinterpret any scientific module. Do not invent quantitative data, values, curves, legends, color bars, equations, experimental results, or measurement labels. No marketing poster style, no decorative icons, no watermark.
```

---

## 简短审查提醒

生成后请重点审查科学结构、箭头方向、数学符号下标（如 $M_s$、$\hat{M}$、$R_{\mathrm{neg}}$、$\mathbf{E}_p$、$\mathbf{Q}_\ell$、$\mathbf{S}_\ell$、$1 - R_\ell^2$、$\Delta_p$、$\tau_0$）、图中文字是否严格落在允许清单内，以及 IEEE TIFS 黑白/彩色打印可读性；如需更少文字标签的极简版提示词可随时衍生。
