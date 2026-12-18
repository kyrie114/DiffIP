# Section III 源码审计备注（冻结协议，2026-11-30）

这份备注记录方法节可以写什么、不能写什么。依据是库与迁移脚本的当前实现，加上已落盘特征上的 CPU 重算，以及一个两层合成 Transformer。没有重跑 7B 前向，没有改动任何已有 `.tex`，没有重拟合 20 方向阈值，没有覆盖 v4 特征或分数。

粘贴用的英文方法节和中文对照附在文末。正文与公式用 `deepred`，表和算法在颜色组外。文中不写 `\cite`。

## 备注：写进论文之前先看这六条

1. 注册比较是成对扰动云上的八维 AOPP。库指标里的单调动态规划没有被 LLM 打分调用。手造 \(4\times 4\) 局部距离上，动态规划路径代价是 5.6，按槽位平均是 1.4。
2. 发布时承诺是探针日程和已注册的参考云，不是一个绝对相似度截止。20 方向规则是只减锚点、不除队列标准差的单冒充者 T-norm。校准种子上的最大值才是工作阈值；代码另存的 0.95 分位数不参与通过与否。同一 32 条提示的不同种子不满足可交换，因此 \(1/33\) 的 split-conformal 有限样本界不成立。
3. \(S=\exp(-\mathrm{mean}\,J^\star)\) 与 \(S^{\mathrm{norm}}=\exp(-\mathrm{mean}\,\phi)\) 不是同一估计量的两种写法。20 方向上都是 18/20，失败方向不同，四次翻转。第 0 槽受害侧能量中位数 \(1.41\times 10^{-4}\)，中间槽约 2.4–2.5，所以两把标尺给深度的票不一样。合成网里探针不旋转时 \(S\) 仍有 0.997，FVU 已经是 0.778。
4. 当前代码的 PCA 固定 `svd_solver="full"`（精确 SVD，确定性，无需 `random_state`）。已发表表的注册云使用的是 scikit-learn 默认 `svd_solver="auto"`，在 \(512\times\{3584,4096\}\) 且取 8 个成分时选出 randomized range finder：10 个过采样、7 次幂迭代、不设种子、不白化。合成网最大维远小于 500，同一规则选出全 SVD。精确 Gram 主成分与种子固定的 range finder 没有改变 11520 条判决的计数；不设种子时 MPT 上最大漂移 \(4.7\times 10^{-4}\)，计数仍不变。方法节写出当前求解器 `full` 即可；已发表表按旧口径产出，不必重算。
5. 计算不变性只在三条前提下成立：置换时增益随之下标移动，一般正交时先把增益折叠成 1，并且输入嵌入和探针都右乘同一个 \(Q\)。正对角、未旋转的探针、固定不动的嵌入，都在陈述之外。bfloat16 下稠密正交不是恒等（平均 FVU 0.196）。真实权重置换相对种子 0 的通道置换，相对均方根约 \(2.5\times 10^{-3}\)，不是逐项恒等。坐标双曲正切在 \(\sigma=2\times 10^{-3}\) 处接近恒等，不能当成自适应雅可比平滑攻击已经测过。
6. 100 步上限是已实现方法的一部分。4992 个块里 1727 个没有达到 \(10^{-8}\)。把上限放到 400，48 个 chat 块里有一块的 \(J^\star\) 下降 \(2.2\times 10^{-3}\)。这 48 块没有送回门控。不要在不重算 Section V 的情况下把 100 改成 400。

## 与词锚方案里那组合成数不要混读

`试验方案_词锚等变探测与双视角PCA验证.md` 开头的四层合成数（端到端盲审计后 \(S^{\mathrm{norm}}\) 落到 0.43 附近、极端各向异性约 0.53、同一权重 \(T=12\) 对 \(T=14\) 约 0.39）来自另一套脚本。本备注的合成网是两层、宽 32、四头、RoPE、SiLU，打分是论文用的八成分 AOPP。定性方向一致：探针或嵌入不随 \(Q\) 走，无量纲分数会离开自比较；非常数对角不被吸收；token 长度改变顺序高斯流。两套数字不能逐行替换。本备注没有重跑那份四层脚本，也没有启动词锚方案的 G1–G4。

词锚方案把「bfloat16 可能吞掉过小的相对噪声」列为待证伪风险。本审计只覆盖注册尺度 \(\sigma=2\times 10^{-3}\)：Llama-2 嵌入步长 50 的 640×4096 切片上，均方根 \(1.69\times 10^{-2}\)，该 dtype 中的 \(\sigma\) 是 \(1.999\times 10^{-3}\)，98.7% 的条目相对干净嵌入发生了变化，实现扰动均方根 \(2.00367\times 10^{-3}\)，意图值 \(2.00354\times 10^{-3}\)。注册探针没有被网格抹掉。这不回答更小 \(\sigma_{\mathrm{rel}}\) 的甜区。

## 仍待拍板

本稿按第一项写完，只为了有一份能编译的完整方法节。三项都没有替作者选定。

| 事项 | 本稿临时采用 | 另一选项 |
|---|---|---|
| 叙事 | 紧凑工程叙事，前提用列举，无 Proposition 环境 | 把三条前提提升为命题，反例留在表内。实验不用重跑 |
| 协议 | 冻结双标尺、`full` 求解器（已发表表按 `auto` 口径产出）、无约束 \(s\)、100 步、单位阵起点，照实写 | 若以后只留一把标尺，留 \(S^{\mathrm{norm}}\) 并重算 Section V。\(s\ge 0\)、多起点、换求解器都不改变已计数的 11520 条判决 |
| 披露位置 | 嵌入旋转边界和坐标 tanh 一句留在不变性小节 | 反例表和 tanh 一句可以挪到局限性。嵌入与探针必须乘同一个 \(Q\) 是命题前提，前提本身留在方法节 |

## 公式与代码

手工交替和 `diffip/reversion.py` 的 `fit_step_alignment` 相对误差最大 \(2.42\times 10^{-15}\)。\(X,Y\) 取 \(n\times d\)（行是配对样本）时，法方程是 \([(R^\top R)\odot(X^\top X)]s=\mathrm{diag}(X^\top YR)\)。写成 \(XX^\top\) 与这个形状矛盾，方法节用前者。

| 步骤 | 位置 | 实现里真正发生的事 |
|---|---|---|
| 尺度、种子、\(n=128\) | `llm_migration_v4/common.py` 80–82、302–308 | 每次重播种；第 0 个是干净嵌入；其后 127 个顺序正态，dtype 等于嵌入 |
| 四个深度 | `common.py` 225–226，`collect.py` 73–76 | \(\ell_j=\mathrm{round}(j(L_{\mathrm{tot}}-1)/3)\)；32 层为 \(\{0,10,21,31\}\)；剪枝后对缩减深度重算，对齐按存储槽 |
| 加载与池化 | `common.py` 296、312–335，`collect.py` 94 | bfloat16；读块输出（返回栈下标 \(\ell+1\)）；token 无加权均值；掩码全 1；含分词器默认特殊符；存 float32 |
| 对齐的权重置换 | `common.py` 343–351，`collect.py` 97–99 | 噪声加在干净基，再按同一置换重排。只有这一条伪装走前向 |
| 特征空间置换与对角 | `llm_migration_v4/score.py` 112–131 | 从已存 chat 张量导出。置换种子 1，对角种子 0，对角元在 \([0.25,4]\)。不是第二次前向 |
| 子空间 | `diffip/preprocessing.py` 47–60 | 两侧各自 PCA，四层先堆叠，不白化，不传求解器、不传种子。\(d=\min(8,Ln-1,D_s,D_v)=8\) |
| 默认 SVD | scikit-learn 1.9.1 `decomposition/_pca.py` 408、524–536；`utils/extmath.py` 586–589 | 注册云走 randomized range finder。合成云走 full SVD |
| AOPP | `diffip/reversion.py` 13–20、46–71 | \(J^\star=\mathrm{SSE}/n\)，不除以维数；\(R\in O(d)\)；\(s\) 无约束；从 \(I\) 和全 1 出发；容差 \(10^{-8}\)；最多 100 步；调用方忽略收敛标志 |
| \(S\) | `score.py` 141–145，`suite_sota.py` 1024–1032 | 四层槽位平均后取指数 |
| FVU 与 \(S^{\mathrm{norm}}\) | `suite_sota.py` 1036–1061 | \(\phi=\mathrm{clip}(J^\star/\max(v,10^{-12}),0,1)\)，\(v\) 是受害侧 PCA 能量。该函数注释里的 GL(\(d\)) 仿射不变没有写入方法节 |
| 库动态规划 | `diffip/metric.py` 46–67，`diffip/dynamic.py` 20 | LLM 打分不调用 |
| 20 方向 | `exp_d_prompt_calib.py` 13–15、76–105 | 三剪枝与五模型组分别要求评估种子上召回 \(\ge 0.90\)，汇集假阳 \(\le 0.10\)。中文续训导数不进组。0.95 分位数只存储 |
| 四基座表 | `suite_sota.py` 1182–1197 | 用 \(S^{\mathrm{norm}}\)，对有序锚点–留出对平均 AUC，以及留出裕度 0.95 分位处的真阳率 |
| 特征空间伪装 | `suite_sota.py` 813–850 | \((HR)\mathrm{diag}(\gamma)\) 不重新前向。正交因子可被吸收，非常数对角不能 |
| 权重侧恒等检查 | `score_weight_camouflage.py` 48–79、89–144 | 块对角 64，NumPy 种子 2026。恒等检查只比较一层、64 行的线性乘积，不检查整块 RMSNorm |

CRN 只在 \((T,D)\) 相同时成立。相对 Llama-2 基座，32 条提示里长度不同的条数：Qwen2.5-7B 为 32，Llama-3-8B 为 27，Llama-1-7B 为 32，Baichuan-7B 为 29，MPT-7B 为 31。Llama-2 chat 为 0。Qwen 宽度是 3584。跨分词器仍然按抽取序号配对，这是 Procrustes 的假设，不是公共噪声张量。

## 实验 A：两把标尺

同一套种子固定的 randomized 投影。两把标尺都是 18/20，接受的不是同一组方向。

| 读出 | 失败方向 | 准确率 | 假阳 | 曲线下面积 |
|---|---|---|---|---|
| \(S\) | (R=Qwen2.5, C=MPT)、(R=Llama-3, C=MPT) | 11409/11520 | 33/1280 | 均值 0.999817 |
| \(S^{\mathrm{norm}}\) | (R=Llama-3, C=Baichuan)、(R=MPT, C=Baichuan) | 11493/11520 | 27/1280 | 20 个方向都是 1；召回 10240/10240 |

面积为 1 不表示工作阈值没有假阳。\(S\) 下假阳 33、漏报 78；\(S^{\mathrm{norm}}\) 下假阳 27、漏报 0。四次翻转里，原始分的假阳在 MPT 尾部，无量纲分的假阳在 Baichuan 尾部。已发表原始分计数与这次重算的整数一致。

## 实验 B：两层合成网的边界

宽度 32，四头，旋转位置编码，SiLU，归一化 \(\varepsilon=10^{-6}\)，32 个探针，尺度 \(2\times 10^{-3}\)，四条序列，float64，八成分全 SVD。自比较 FVU 最大 \(2.6\times 10^{-30}\)。

前提内，精确算术下块输出满足 \(h'=hQ\)，分数与自比较一致：

| 情形 | 相对 \(hQ\) 的最大绝对误差 | 最大 FVU | 最小 \(S^{\mathrm{norm}}\) |
|---|---:|---:|---:|
| 置换，嵌入与探针对齐 | \(3.0\times 10^{-15}\) | \(1.8\times 10^{-27}\) | 1 |
| 折叠后的一般正交，探针对齐 | \(6.9\times 10^{-15}\) | \(2.4\times 10^{-27}\) | 1 |
| 折叠后的块对角正交，探针对齐 | \(5.3\times 10^{-15}\) | \(2.8\times 10^{-27}\) | 1 |

前提外：

| 情形 | 相对 \(hQ\) | 最大 FVU | 最小 \(S^{\mathrm{norm}}\) |
|---|---:|---:|---:|
| 折叠正交，探针留在原基 | 0.127 | 0.778 | 0.459 |
| 正交，非常数增益未折叠 | 1.64 | 0.180 | 0.836 |
| 折叠正交，嵌入不动 | 3.46 | 0.807 | 0.446 |
| 置换，嵌入不动 | 4.72 | 0.769 | 0.464 |
| 折叠正对角，噪声随对角缩放 | 5.97 | 0.439 | 0.645 |
| 折叠正对角，噪声不缩放 | 5.96 | 0.567 | 0.567 |
| 特征空间置换 | — | \(1.4\times 10^{-27}\) | 1 |
| 特征空间正交 | — | \(5.0\times 10^{-28}\) | 1 |
| 特征空间对角 \([0.25,4]\) | — | 0.095 | 0.909 |
| 特征空间各向同性因子 0.3 | — | \(8.3\times 10^{-12}\) | 1 |

float32 的一次折叠正交前向，激活最大绝对误差 \(2.1\times 10^{-6}\)；另一次同算术前向的八成分全 SVD 平均 FVU 为 \(3.9\times 10^{-10}\)。这两次不是同一次抽样。bfloat16 激活均方根误差 \(1.1\times 10^{-2}\)，云均方根 0.74；一次 bfloat16 前向的平均 FVU 为 0.196，\(S^{\mathrm{norm}}=0.822\)，\(S=0.999\)。

已存 Llama-2 chat 上，采集到的权重置换云相对种子 0 通道置换：prompt 0 相对均方根 \(2.54\times 10^{-3}\)，八条提示 \(2.82\times 10^{-3}\)，最大绝对条目 2.0。相对未置换云和种子 1 置换，相对均方根都是 1.41。没有做 7B 稠密端到端旋转，也没有训练雅可比平滑器。

## 实验 C：求解器与截断

13 个模型，1248 对，4992 个块。1727 个块在 100 步内没有达到 \(10^{-8}\)。没有任何一步使平方和上升超过 \(10^{-6}\)。FVU 裁剪没有触发。全部无约束拟合的尺度坐标非负。负尺度可以被吸收进 \(O(d)\)，所以非负约束不扩大模型类；注册拟合也没有用到负坐标。

非负裁剪、取绝对值、以及「单位阵加五个随机正交起点」，只在四朵云上比较：Llama-2 chat、特征空间对角、Qwen2.5-7B、MPT-7B。相似度漂移都是 0。多起点没有超过单位阵，这不是全局最优证书。

精确 Gram 主成分相对种子 0 的 range finder，\(S\) 最大绝对漂移 \(3.1\times 10^{-4}\)，\(S^{\mathrm{norm}}\) 为 \(1.8\times 10^{-4}\)，都在 MPT。两张混淆表的整数计数与已发表原始分一致。不设种子的 range finder 相对种子 0，MPT 上 \(S\) 移动 \(4.7\times 10^{-4}\)，已计数的判决不变。

## 编译

方法节以 IEEEtran `journal`、10pt、双栏单独编译。`pdflatex` 两遍，退出码都是 0。第二遍日志没有 Warning、Error、Overfull、Underfull，共 4 页。检查用外层加了 `\raggedbottom`，避免短文末栏被拉齐；粘贴节本身不含这条命令。放进全文后若该类使用 `\flushbottom`，末栏警告只会在整篇的最后一页出现，不会由这一节单独产生。

## 有意不写入方法节的句子

- 不写「GL(\(d\)) 仿射不变」。特征空间和对角、以及折叠后的环境正对角，实测都不被吸收。
- 不写动态规划是 LLM 协议的一部分。
- 不写 split-conformal 保证了假阳率。
- 不写 bfloat16 抹掉了 \(2\times 10^{-3}\) 的探针。
- 不写权重置换与特征置换逐项相同。
- 不写 100 步迭代已经收敛，或不写多起点证明了全局最小。
- 不把四基座的 \(S^{\mathrm{norm}}\) 表说成 20 方向门控的输出，也不把 20 方向的原始分说成四基座表的输出。
- 不把坐标 tanh 在这个探针尺度上的近恒等，写成自适应平滑攻击失败。

---

# 附录 A：可粘贴的 Section III

导言区另加：

```latex
\usepackage{amsmath,amssymb}
\usepackage{algorithm}
\usepackage{algorithmic}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{array}
\definecolor{deepred}{RGB}{139,0,0}
\hyphenation{Pro-crus-tes an-iso-trop-ic}
```

节正文从下一行代码块开始，到附录 B 之前结束。

```latex
\section{Methodology}
\label{sec:method}
{\color{deepred}
This section specifies the comparison that the experiments compute.
A suspect and a reference are scored from paired perturbation clouds.
The library metric's dynamic program is not part of that comparison.
Two scalars are defined, and they are not interchangeable.
Computational invariance is stated only under the premises in
Section~\ref{sec:invariance}.
The release-time commitment is the probe schedule together with the
enrolled reference cloud. It is not an absolute similarity cutoff, and
it does not carry a split-conformal finite-sample bound.

\subsection{Committed probe}
\label{sec:probe}
The schedule fixed before a suspect is presented consists of 32 prompts,
three generator seeds $(123,1123,2123)$, $n=128$ draws per prompt, noise
scale $\sigma=2\times 10^{-3}$, and four depth indices. For a stack of
$L_{\mathrm{tot}}$ blocks the indices are
\begin{equation}
\label{eq:depth}
\ell_j=\mathrm{round}\!\left(\frac{j\,(L_{\mathrm{tot}}-1)}{3}\right),
\quad j=0,1,2,3.
\end{equation}
On a 32-block model this is $\{0,10,21,31\}$. The enrolled artifact is
the reference model's response to that schedule. The registered test
then compares models by a margin against an anchor.

For prompt $p$ and seed $s$, a generator is reseeded and then consumed
in order. Draw $0$ is the clean embedding
$e_p\in\mathbb{R}^{1\times T_p\times D}$.
Draws $1,\ldots,n-1$ are $e_p+\sigma\varepsilon_{p,s,i}$, with
$\varepsilon$ standard normal, formed in the embedding's dtype.
The implementation loads the network in bfloat16, so both the embedding
and the Gaussian are bfloat16. On a stride-50 slice of the Llama-2 input
embedding, 640 rows by 4096 columns, the root-mean-square entry is
$1.69\times 10^{-2}$. In that dtype, $\sigma$ is stored as
$1.999\times 10^{-3}$, $98.7\%$ of the perturbed entries differ from the
clean embedding, and the realized perturbation root-mean-square is
$2.00367\times 10^{-3}$ against an intended
$2.00354\times 10^{-3}$. The probe is small relative to the embedding,
and the bfloat16 grid does not erase it.

The same seed reproduces the same tensor when $(T_p,D)$ is unchanged.
A different token length consumes a different number of Gaussian draws,
so later draws in the same reseeded stream change. The construction is
therefore a common-random-number (CRN) design only while the suspect and
the reference present the same shape. Llama-2 chat matches the Llama-2
base length on all 32 prompts. Against the Llama-2 base, the length
differs on 32/32 prompts for Qwen2.5-7B, 27/32 for Llama-3-8B, 32/32 for
Llama-1-7B, 29/32 for Baichuan-7B, and 31/32 for MPT-7B. Qwen2.5-7B also
has width $3584$ rather than $4096$. On those pairs the shared object is
the seed and the draw index, not a common noise tensor. Rows of the two
clouds are still paired by draw index. That pairing is an assumption of
the orthogonal Procrustes step.

The forward reads hidden states at the block outputs, index $\ell_j+1$
in the returned stack (index 0 is the embedding). The attention mask
passed with the probe is entirely ones. The recorded vector is the
unweighted mean over the encoded token axis, including the tokenizer's
default special tokens, with no padding mask. The stored array has shape
$32\times 3\times 4\times 128\times D$ in float32. When depth is reduced
before probing, \eqref{eq:depth} is applied to the reduced depth. Later
alignment pairs stored slot $j$ with stored slot $j$.

One collected disguise realigns the noise with the model. For the
residual permutation of Llama-2 chat, noise is added in the clean
embedding basis and the perturbed tensor is then permuted by the same
permutation that was applied to the weights. That is the aligned case of
Section~\ref{sec:invariance}. Feature-space permutation and feature-space
diagonal scaling, used for two of the registered positives, do not rerun
this forward. They act on the stored chat tensor.

\subsection{Subspace, anisotropic Procrustes, and the two scalars}
\label{sec:aopp}
Each cloud is reduced by its own principal-component analysis. The four
stored blocks are stacked before the fit, so one basis in
$\mathbb{R}^{D}$ serves all four depths, and the scores are split back
into four blocks of $128$ rows. With $L=4$ the component count is
\begin{equation}
d=\min\{8,\,Ln-1,\,D_{s},\,D_{v}\}=8
\end{equation}
on every cloud in the registered panel. The implementation calls the
default solver and passes no random seed. On a centered matrix of shape
$512\times D$ with $D\in\{3584,4096\}$, that default is the randomized
range finder of Halko, Martinsson, and Tropp: the matrix exceeds
$500\times 500$, the feature count exceeds $1000$, and eight components
are below $80\%$ of the short side, so the covariance-eigenvalue shortcut
does not apply. The finder draws ten extra dimensions and runs seven
power iterations, because eight components are also below one tenth of
the short side. Its generator is the process-wide NumPy stream.
There is no whitening. The library routine and the Procrustes step both
subtract the sample mean; the second subtraction is exact given the first.
On the two-block synthetic network of Section~\ref{sec:invariance} the
stacked matrix is far below the $500$ cutoff, so the same default rule
selects the full SVD. The range finder is a property of the registered
$512\times D$ clouds.

Let $X,Y\in\mathbb{R}^{n\times d}$ be one pair of centered score blocks,
rows paired, columns the coordinates. The anisotropic orthogonal
Procrustes (AOPP) problem solved for that block is
\begin{equation}
\label{eq:aopp}
J^{\star}(X,Y)
=\min_{R\in O(d),\,s\in\mathbb{R}^{d}}
\frac{1}{n}
\bigl\|R\operatorname{diag}(s)\,X^{\top}-Y^{\top}\bigr\|_{F}^{2}.
\end{equation}
$J^{\star}$ is the Procrustes disparity. $O(d)$ includes reflections.
The solver alternates from $R=I$ and $s=\mathbf{1}$, for at most 100
iterations. With $s$ held fixed, $R$ is Sch\"onemann's solution of the
ordinary orthogonal Procrustes problem on the scaled rows. With $R$ held
fixed, $s$ is the unconstrained least-squares solution of
\begin{equation}
\label{eq:normal}
\bigl[(R^{\top}R)\odot(X^{\top}X)\bigr]s
=\operatorname{diag}(X^{\top}YR).
\end{equation}
When $R$ is exactly orthogonal the normal equation separates, and
\begin{equation}
\label{eq:scale}
s_{k}=\frac{\langle X_{:k},(YR)_{:k}\rangle}{\|X_{:k}\|^{2}}.
\end{equation}
A negative coordinate of $s$ does not enlarge the model class:
$R\operatorname{diag}(s)
=(R\operatorname{diag}(\operatorname{sign}s))\operatorname{diag}(|s|)$,
and the first factor remains in $O(d)$.
The code neither folds that sign nor constrains $s\ge 0$.
On all $1248\times 4$ block fits of the Llama-2 panel every fitted
coordinate was nonnegative. Forcing $s\ge 0$, and separately replacing
$s$ by $|s|$, changed no similarity on the four clouds where those
variants were scored: Llama-2 chat, the feature-space diagonal, Qwen2.5-7B,
and MPT-7B. No iteration on the $4992$ fits increased the sum of squares
by more than $10^{-6}$.

The iteration stops when successive sums of squares differ by at most
$10^{-8}$, or at step 100, whichever comes first. The score uses the last
iterate and ignores the convergence flag. Of the $4992$ block fits,
$1727$ did not meet the tolerance. On 48 block fits from the Llama-2 chat
cloud, four prompts by three seeds by four blocks, 15 were in that set.
Raising the cap from 100 to 400 iterations on those 48 fits lowered one
block's disparity by $2.2\times 10^{-3}$. That sample was not passed back
through the decision rule, so the registered scores remain the
identity-started, 100-step truncation. On the same four clouds, five
additional random orthogonal starts under the same cap never beat $R=I$.
The truncation is not a certificate of a stationary point.

The block discrepancy passed to the decision rule is the arithmetic mean
of the four index-aligned disparities. The library metric instead builds
the full $L\times L$ matrix and runs a monotone dynamic program. That
program is not called. On a hand-built $4\times 4$ matrix its path cost
was $5.6$ and the index-aligned mean was $1.4$. The raw similarity is
\begin{equation}
\label{eq:sraw}
S=\exp\Bigl(-\frac{1}{L}\sum_{\ell=1}^{L}J^{\star}_{\ell}\Bigr).
\end{equation}
The dimensionless companion divides each disparity by the victim's
centered energy in the same score coordinates. The fraction of variance
unexplained (FVU) and its similarity are
\begin{equation}
\label{eq:fvu}
v_{\ell}=\frac{1}{n}\|Y_{\ell}\|_{F}^{2},
\quad
\phi_{\ell}
=\operatorname{clip}\!\bigl(J^{\star}_{\ell}/\max(v_{\ell},10^{-12}),\,0,\,1\bigr),
\end{equation}
\begin{equation}
\label{eq:snorm}
S^{\mathrm{norm}}
=\exp\Bigl(-\frac{1}{L}\sum_{\ell=1}^{L}\phi_{\ell}\Bigr).
\end{equation}
Because the disparity is already divided by $n$, $\phi_{\ell}$ equals
$\|R\operatorname{diag}(s)X^{\top}-Y^{\top}\|_{F}^{2}/\|Y^{\top}\|_{F}^{2}$
before the clip. The clip did not bind on the $4992$ block fits: every
raw ratio already lay in $[0,1]$. The two scalars weight depths
differently. Across the $1248$ reference clouds, the median victim energy
by stored slot was $1.41\times 10^{-4}$, $2.36$, $2.53$, and $0.935$.
Slot 0, the first block output, is three to four orders of magnitude
quieter than the middle slots (minimum $3.91\times 10^{-5}$).
The mean of $J^{\star}_{\ell}$ is dominated by the high-energy slots.
The mean of $\phi_{\ell}$ gives the quiet slot a comparable vote.
Replacing $S$ by $S^{\mathrm{norm}}$ changes the estimator.

On the registered 20-direction panel, with the same seeded randomized
projections, both estimators accept 18 of 20 directions, and they do not
accept the same 18. Under $S$ the held-out failures are Qwen2.5 anchored
at MPT and Llama-3 anchored at MPT: accuracy $11409/11520$, false-positive
count $33/1280$, mean area under the curve $0.999817$.
Under $S^{\mathrm{norm}}$ those two directions pass, and Llama-3 anchored
at Baichuan together with MPT anchored at Baichuan fail: accuracy
$11493/11520$, false-positive count $27/1280$, recall $10240/10240$, and
area under the curve equal to 1 on every direction. Area 1 does not mean
the operating threshold has no false positives. The threshold is a maximum
over a different seed, defined in Section~\ref{sec:decision}.
A rescore that replaced the randomized range finder by the exact Gram
principal components reproduced both confusion tables to the integer.
The largest absolute similarity drift between those two projections was
$3.1\times 10^{-4}$ for $S$ and $1.8\times 10^{-4}$ for $S^{\mathrm{norm}}$,
both on MPT. Drawing the range finder from the unseeded process stream,
rather than from a fixed seed, moved one MPT similarity under $S$ by
$4.7\times 10^{-4}$. Those drifts did not change a counted decision.
The published raw-score counts match this rescore to the integer.
\par}

\normalcolor
\begin{table*}[!t]
\normalcolor
\caption{Invariance boundary on the two-block synthetic network.
$J^{\star}$ is the Procrustes disparity \eqref{eq:aopp}, averaged over
the two blocks. FVU is $\phi$ in \eqref{eq:fvu} before the exponential.
Identity is the maximum absolute error against $hQ$.
Feature-space rows have no forward pass.
The synthetic matrices lie below the $500$ cutoff, so these fits use the
full SVD.}
\label{tab:boundary}
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lccc@{}}
\toprule
Case & Identity & $\max$ FVU & $\min S^{\mathrm{norm}}$ \\
\midrule
Permutation, embedding and probe included & $3.0\times 10^{-15}$ & $1.8\times 10^{-27}$ & $1$ \\
Folded orthogonal, probe included & $6.9\times 10^{-15}$ & $2.4\times 10^{-27}$ & $1$ \\
Folded block-orthogonal, probe included & $5.3\times 10^{-15}$ & $2.8\times 10^{-27}$ & $1$ \\
Folded orthogonal, probe left unrotated & $0.127$ & $0.778$ & $0.459$ \\
Orthogonal, non-constant gain not folded & $1.64$ & $0.180$ & $0.836$ \\
Folded orthogonal, embedding held fixed & $3.46$ & $0.807$ & $0.446$ \\
Permutation, embedding held fixed & $4.72$ & $0.769$ & $0.464$ \\
Folded positive diagonal, noise scaled with it & $5.97$ & $0.439$ & $0.645$ \\
Folded positive diagonal, noise not scaled & $5.96$ & $0.567$ & $0.567$ \\
\midrule
Feature-space permutation & -- & $1.4\times 10^{-27}$ & $1$ \\
Feature-space orthogonal & -- & $5.0\times 10^{-28}$ & $1$ \\
Feature-space diagonal on $[0.25,4]$ & -- & $0.095$ & $0.909$ \\
Feature-space isotropic factor $0.3$ & -- & $8.3\times 10^{-12}$ & $1$ \\
\bottomrule
\end{tabular}
\end{table*}

{\color{deepred}
\subsection{Where the score is invariant}
\label{sec:invariance}
% Placement option: this subsection states the invariance premises.
% The embedding-fixed rows and the one-sentence smoother remark can move
% to the limitations section without changing the premises.
Let a pre-norm residual block contain a root-mean-square normalization,
a residual write, and linear maps that read or write the residual stream.
Rotary embedding, when present, is applied after the read maps. Write $h$
for a row activation. For $Q\in O(D)$, the right action $h\mapsto hQ$ is a
computational intertwiner of the block when it extends to the weights as
follows.
\begin{enumerate}
\item If $Q$ is a coordinate permutation, permute each normalization gain
with $Q$, replace each read matrix $W$ by $WQ$, and replace each write
matrix by $Q^{\top}W$. No folding is required.
\item If $Q$ is any other orthogonal matrix, first fold each gain into the
following read matrices and replace the gain by the constant vector $1$.
Then apply the same read and write replacements. A non-constant gain that
is not folded lies outside the statement.
\item In both cases the input embedding is replaced by $EQ$, and every
probe is pushed through the same $Q$. The perturbed input of the
transformed network is $(e+\sigma\varepsilon)Q$, not
$EQ+\sigma\varepsilon$.
\end{enumerate}
Under those three premises, exact arithmetic sends every block output
through the same right multiplication by $Q$.
Principal-component analysis on each cloud, followed by \eqref{eq:aopp},
absorbs that action. The scores of the transformed cloud differ from the
original scores by an orthogonal $d\times d$ matrix, and $R$ fits it. The diagonal $s$ is not
required for this absorption. Consequently the disparity, the FVU, $S$,
and $S^{\mathrm{norm}}$ match the comparison of a cloud with itself.
That is the computational invariance claimed here.

The premises were checked on a two-block synthetic network of width 32,
four heads, rotary pairs, a SiLU gate, normalization epsilon $10^{-6}$,
32 probes at scale $2\times 10^{-3}$, and four token sequences, scored
with eight components and the full SVD. Self-comparison FVU was at most
$2.6\times 10^{-30}$. Table~\ref{tab:boundary} records the largest
departure from the rotated cloud and the worst FVU. Rows 1--3 are the
premises above, including a block-diagonal orthogonal matrix of the kind
used by the weight-space checks. Rows 4--9 drop one premise at a time.
Rows 10--13 apply the map to the collected tensor and do not rerun the
network. A feature-space permutation or rotation is absorbed. A
feature-space diagonal is not. An isotropic shrink of a centered cloud is
absorbed, because it is a scalar diagonal in every basis. A
coordinate-wise hyperbolic tangent at this probe scale is nearly the
identity on the cloud. It is not evidence about a large nonlinear
smoother.

The arithmetic premise is part of the statement. One float32 forward of
the folded orthogonal intertwiner moved activations by at most
$2.1\times 10^{-6}$.
Scored with eight components and the full SVD, that arithmetic gave mean
FVU $3.9\times 10^{-10}$.
One bfloat16 forward left activation root-mean-square error
$1.1\times 10^{-2}$ on a cloud of root-mean-square $0.74$.
The same scoring of one bfloat16 forward gave mean FVU $0.196$,
with $S^{\mathrm{norm}}=0.822$ and $S=0.999$. A permutation is an
index map, so it does not pay the dense bfloat16 product inside $Q$
itself. On the stored Llama-2 chat tensors, the collected
weight-permutation cloud matches a seed-0 channel permutation of the
clean chat cloud at relative root-mean-square $2.54\times 10^{-3}$ on
prompt 0 and $2.82\times 10^{-3}$ on eight prompts, with a maximum
absolute entry of $2.0$. The same comparison against the unpermuted
cloud, and against the seed-1 permutation used by the feature-space
positive, has relative root-mean-square $1.41$. The deployed permutation
is the intertwiner up to that bfloat16 residual. It is not an entrywise
identity.

Table~\ref{tab:boundary} also shows why $S$ cannot witness the boundary.
In the unrotated-probe row, $S$ stays at $0.997$ while the FVU reaches
$0.778$. Absolute $J^{\star}$ is a few thousandths because the synthetic
cloud energy is small, so \eqref{eq:sraw} saturates. The fraction in
\eqref{eq:snorm} does not.

\subsection{Single-impostor margin and the registered split}
\label{sec:decision}
The registered comparison does not threshold $S$ directly. One model in a
negative pool is the anchor $a$ and another is the held-out impostor $u$.
The location-only single-impostor T-norm of a third model $x$, on prompt
$p$ and seed index $k$, is the margin
\begin{equation}
\label{eq:margin}
m_{k}(x;p)=S(x;p,k)-S(a;p,k).
\end{equation}
The anchor is one model, and the margin has no cohort scale in the
denominator. The threshold is the maximum of the held-out impostor's
margins on the calibration seed,
\begin{equation}
\label{eq:threshold}
t(a,u)=\max_{p}\,m_{0}(u;p),
\end{equation}
where seed index $0$ is generator seed $123$. The test labels $x$
positive when $m_{k}(x;p)\ge t(a,u)$. A tie counts as positive. Seed
index $0$ is not reused for the false-positive and recall counts. Seed
indices $1$ and $2$, generator seeds $1123$ and $2123$, are the
evaluation split. The area under the curve uses all three seeds and is
not the acceptance test.

A direction passes when, on each evaluation seed, both acceptance groups
have recall at least $0.90$ and the pooled false-positive rate is at most
$0.10$. The two groups are the three pruning models, and the five-model
group of fine-tuning, residual permutation, feature-space permutation,
feature-space diagonal scaling, and depth reduction. The continued
Chinese derivative is scored and sits in neither group. The other three
negatives in the pool of five do not enter that direction's
false-positive count. A linearly interpolated $0.95$ quantile of the
calibration margins is stored beside \eqref{eq:threshold} and is not the
operating threshold.

This split is not a split-conformal test. For $n_{c}$ exchangeable
calibration scores and one exchangeable test score, the rule that flags
the test score when it exceeds the calibration maximum has the
finite-sample bound
\begin{equation}
\label{eq:conformal}
\mathbb{P}\bigl(m_{\mathrm{test}}\ge \max_{i}m_{i}\bigr)
=\frac{1}{n_{c}+1}
\end{equation}
under a continuous distribution, here $1/33$ if the 32 prompts were the
exchangeable sample. Three facts block the equality. The calibration and
evaluation scores are different seeds of the same 32 prompts, so the test
sample is not a fresh prompt. Prompt margins on a fixed seed are not
exchangeable with each other: the probe texts differ in length, language,
and domain, and a single hard prompt sets $t$ for every other prompt.
The stored $0.95$ quantile is a linearly interpolated order statistic,
not the conformal rank $\lceil(n_{c}+1)(1-\alpha)\rceil$.
The false-positive rates in Section~\ref{sec:aopp} are counts on the
evaluation seeds. They are not that finite-sample bound.

The four-base tables consume a different readout of the same block
solver. They use $S^{\mathrm{norm}}$, form the margin \eqref{eq:margin}
on every ordered pair from a negative pool, and average, over those
pairs, the area under the curve and the true-positive rate at the $0.95$
quantile of the held-out margins. That quantile is not
\eqref{eq:threshold}, and those tables are not the 20-direction gate.
Reporting either number as the output of the other rule contradicts the
implementation.
\par}

\normalcolor
\begin{algorithm}[!t]
\normalcolor
\caption{One committed cloud and its two similarities.
$S$ is the registered 20-direction scalar.
$S^{\mathrm{norm}}$ is the four-base scalar.}
\label{alg:score}
\begin{algorithmic}[1]
\REQUIRE prompt $p$, generator seed $s$, reference cloud
\STATE reseed the generator; set draw 0 to the clean embedding
\FOR{$i=1$ to $127$}
\STATE add $\sigma$ times one bfloat16 normal of the embedding shape
\ENDFOR
\IF{a permutation commitment is present}
\STATE permute the $128$ draws by that index
\ENDIF
\STATE forward; average tokens at the four block outputs
\STATE fit one eight-component PCA per model on its $512\times D$ stack
\FOR{each stored block}
\STATE run \eqref{eq:aopp} from $R=I$, $s=\mathbf{1}$, at most 100 steps
\STATE record $J^{\star}$ and the FVU $\phi$ in \eqref{eq:fvu}
\ENDFOR
\STATE return $S$ from \eqref{eq:sraw} and $S^{\mathrm{norm}}$ from \eqref{eq:snorm}
\end{algorithmic}
\end{algorithm}

{\color{deepred}
\subsection{What is deliberately not claimed}
The score is a paired, index-aligned, eight-dimensional AOPP disparity,
averaged over four block slots. The subspace step on the registered
clouds is the unseeded randomized range finder selected by the default
shape rule, and the alternation stops at 100 identity-started steps.
Computational invariance to a residual orthogonal intertwiner requires
the embedding and the probe to be pushed through the same matrix, and
the normalization gain to be folded or permuted, in the arithmetic
actually used. A positive diagonal, a probe left in the unrotated basis,
and a rotation that leaves the embedding fixed are outside that
statement, as Table~\ref{tab:boundary} measures. CRN couples the clouds
only when the token length and the width match. The registered threshold
is a location-only single-impostor T-norm plus a maximum over one seed
of one held-out model. It is not a cohort T-norm, not an absolute
release-time cutoff, and not the split-conformal finite-sample bound
\eqref{eq:conformal}.
\par}
```

# 附录 B：中文对照

本节规定实验实际计算的比较。嫌疑模型与参考模型由成对的扰动云打分。库指标里的动态规划不进入这个比较。这里定义两个标量，二者不能互换。计算不变性只在不变性小节的前提下成立。发布时承诺是探针日程加上已注册的参考云。它不是绝对相似度截止，也不带 split-conformal 有限样本界。

## 已承诺的探针

嫌疑模型出现之前固定的日程是 32 条提示、三个生成器种子 \((123,1123,2123)\)、每条提示 \(n=128\) 次抽取、噪声尺度 \(\sigma=2\times 10^{-3}\)，以及四个深度下标。对共有 \(L_{\mathrm{tot}}\) 块的网络，

\[
\ell_j=\mathrm{round}\!\left(\frac{j(L_{\mathrm{tot}}-1)}{3}\right),\quad j=0,1,2,3.
\]

32 块模型上这是 \(\{0,10,21,31\}\)。注册件是参考模型对该日程的响应。注册测试再用相对锚点的裕度比较模型。

对提示 \(p\) 和种子 \(s\)，生成器先重播种，再按顺序消耗。第 0 次抽取是干净嵌入 \(e_p\in\mathbb{R}^{1\times T_p\times D}\)。第 \(1,\ldots,n-1\) 次是 \(e_p+\sigma\varepsilon_{p,s,i}\)，\(\varepsilon\) 为标准正态，dtype 与嵌入相同。实现以 bfloat16 加载网络，因此嵌入和高斯都是 bfloat16。Llama-2 输入嵌入按步长 50 取出 640 行、4096 列，条目均方根为 \(1.69\times 10^{-2}\)。在该 dtype 中 \(\sigma\) 存成 \(1.999\times 10^{-3}\)，98.7% 的扰动条目与干净嵌入不同，实现的扰动均方根为 \(2.00367\times 10^{-3}\)，意图值为 \(2.00354\times 10^{-3}\)。探针相对嵌入很小，bfloat16 网格没有把它抹掉。

\((T_p,D)\) 不变时，同一种子复现同一张量。token 长度一变，同一次重播种流里后面的抽取就变。因此只有嫌疑侧与参考侧形状相同，这才是 common random numbers（CRN）。Llama-2 chat 在全部 32 条提示上与 Llama-2 基座等长。相对该基座，长度不同的提示数是：Qwen2.5-7B 为 32/32，Llama-3-8B 为 27/32，Llama-1-7B 为 32/32，Baichuan-7B 为 29/32，MPT-7B 为 31/32。Qwen2.5-7B 的宽度还是 3584，不是 4096。这些配对共享的是种子和抽取序号，不是公共噪声张量。两朵云仍按抽取序号配对。该配对是正交 Procrustes 步的假设。

前向读取块输出处的隐藏状态，即返回栈中的下标 \(\ell_j+1\)（下标 0 是嵌入）。随探针传入的注意力掩码全为 1。记录向量是编码 token 轴上的无加权均值，包含分词器默认插入的特殊符，不用填充掩码。存盘数组形状为 \(32\times 3\times 4\times 128\times D\)，float32。探测前若深度被削减，深度公式改在削减后的深度上计算。其后的对齐把存储槽 \(j\) 对存储槽 \(j\)。

有一种已采集的伪装会把噪声重排回模型。Llama-2 chat 的残差置换把噪声加在干净嵌入基上，再按加到权重上的同一置换去置换扰动张量。这是不变性小节的对齐情形。两个注册正例使用的特征空间置换和特征空间对角缩放不重跑该前向，它们作用在已存的 chat 张量上。

## 子空间、各向异性 Procrustes 与两个标量

每朵云用自己的主成分分析降维。四个存储块先堆叠再拟合，因此 \(\mathbb{R}^{D}\) 中的一组基服务全部四个深度，分数再拆回四个 128 行的块。\(L=4\) 时成分数

\[
d=\min\{8,\,Ln-1,\,D_s,\,D_v\}=8
\]

对注册面板中的每一朵云都成立。实现调用默认求解器，不传入随机种子。对中心化后形状为 \(512\times D\)、\(D\in\{3584,4096\}\) 的矩阵，该默认就是 Halko、Martinsson 与 Tropp 的 randomized range finder：矩阵超过 \(500\times 500\)，特征数超过 1000，八个成分低于短边的 80%，协方差特征值捷径不适用。finder 再抽十个维度，并做七次幂迭代，因为八个成分也低于短边的十分之一。它的生成器是进程级 NumPy 流。没有白化。库例程和 Procrustes 步都减样本均值；给定第一次减法，第二次是精确的。不变性小节的两块合成网堆叠后远小于 500 这一截止，同一默认规则在那里选择全 SVD。range finder 是注册 \(512\times D\) 云的性质。

设 \(X,Y\in\mathbb{R}^{n\times d}\) 为一对中心化分数块，行已配对，列是坐标。该块求解的各向异性正交 Procrustes（AOPP）问题是

\[
J^{\star}(X,Y)
=\min_{R\in O(d),\,s\in\mathbb{R}^{d}}
\frac1n
\bigl\|R\operatorname{diag}(s)\,X^{\top}-Y^{\top}\bigr\|_{F}^{2}.
\]

\(J^{\star}\) 是 Procrustes disparity。\(O(d)\) 包含反射。求解器从 \(R=I\)、\(s=\mathbf{1}\) 交替，至多 100 步。\(s\) 固定时，\(R\) 是缩放行上普通正交 Procrustes 问题的 Schönemann 解。\(R\) 固定时，\(s\) 是法方程

\[
\bigl[(R^{\top}R)\odot(X^{\top}X)\bigr]s
=\operatorname{diag}(X^{\top}YR)
\]

的无约束最小二乘解。\(R\) 恰好正交时它按坐标分离，

\[
s_k=\frac{\langle X_{:k},(YR)_{:k}\rangle}{\|X_{:k}\|^{2}}.
\]

\(s\) 的负坐标不扩大模型类：\(R\operatorname{diag}(s)=(R\operatorname{diag}(\operatorname{sign}s))\operatorname{diag}(|s|)\)，前一个因子仍在 \(O(d)\) 中。代码既不折叠这个符号，也不约束 \(s\ge 0\)。Llama-2 面板全部 \(1248\times 4\) 个块拟合的每个坐标都非负。在被打分的四朵云上，强制 \(s\ge 0\) 以及另把 \(s\) 换成 \(|s|\)，相似度都没有变化。这四朵云是 Llama-2 chat、特征空间对角、Qwen2.5-7B 和 MPT-7B。4992 次拟合中没有任何一步使平方和上升超过 \(10^{-6}\)。

迭代在相邻平方和之差不超过 \(10^{-8}\) 时停止，或在第 100 步停止，以先到者为准。分数使用最后一次迭代，忽略收敛标志。4992 个块拟合中有 1727 个没有达到容差。Llama-2 chat 云的 48 个块拟合，即四条提示、三个种子、四个块，其中 15 个属于这一集。把上限从 100 提到 400 后，这 48 个拟合里有一块的 disparity 下降 \(2.2\times 10^{-3}\)。该样本没有送回决策规则，所以注册分数仍是从单位阵出发的 100 步截断。在同样四朵云上，同一上限内另加五个随机正交起点，都没有超过 \(R=I\)。该截断不是驻点证书。

交给决策规则的块差异是四个按槽位对齐的 disparity 的算术平均。库指标则构造完整的 \(L\times L\) 矩阵并运行单调动态规划。那个程序没有被调用。在一张手造的 \(4\times 4\) 矩阵上，其路径代价为 5.6，槽位对齐均值为 1.4。原始相似度是

\[
S=\exp\Bigl(-\frac1L\sum_{\ell=1}^{L}J^{\star}_{\ell}\Bigr).
\]

无量纲伴随量把每个 disparity 除以受害侧在同一分数坐标中的中心化能量。未解释方差分数（FVU）及其相似度是

\[
v_{\ell}=\frac1n\|Y_{\ell}\|_{F}^{2},\quad
\phi_{\ell}=\operatorname{clip}\bigl(J^{\star}_{\ell}/\max(v_{\ell},10^{-12}),0,1\bigr),
\]

\[
S^{\mathrm{norm}}=\exp\Bigl(-\frac1L\sum_{\ell=1}^{L}\phi_{\ell}\Bigr).
\]

因为 disparity 已经除以 \(n\)，裁剪前 \(\phi_{\ell}\) 等于 \(\|R\operatorname{diag}(s)X^{\top}-Y^{\top}\|_{F}^{2}/\|Y^{\top}\|_{F}^{2}\)。裁剪在 4992 个块拟合上没有生效：每个原始比值已经落在 \([0,1]\)。两个标量对深度的加权不同。1248 朵参考云上，受害侧能量按存储槽的中位数是 \(1.41\times 10^{-4}\)、2.36、2.53 和 0.935。第 0 槽，也就是第一个块输出，比中间槽安静三到四个数量级，最小值为 \(3.91\times 10^{-5}\)。\(J^{\star}_{\ell}\) 的均值由高能量槽支配。\(\phi_{\ell}\) 的均值给安静槽可比的一票。用 \(S^{\mathrm{norm}}\) 替换 \(S\) 是更换估计量。

在注册的 20 方向面板上，使用同一套有种子的 randomized 投影，两个估计量都接受 20 个方向中的 18 个，而且接受的不是同一组 18 个。在 \(S\) 下，留出失败方向为 (R=Qwen2.5, C=MPT) 和 (R=Llama-3, C=MPT)：准确率 11409/11520，假阳 33/1280，曲线下面积均值 0.999817。在 \(S^{\mathrm{norm}}\) 下这两个方向通过，而 (R=Llama-3, C=Baichuan) 和 (R=MPT, C=Baichuan) 失败：准确率 11493/11520，假阳 27/1280，召回 10240/10240，每个方向的曲线下面积都是 1。面积为 1 并不表示工作阈值没有假阳。阈值是另一个种子上的最大值。把 randomized range finder 换成 Gram 精确主成分后，两张混淆表的整数计数都被复现。两种投影之间最大的绝对相似度漂移，\(S\) 为 \(3.1\times 10^{-4}\)，\(S^{\mathrm{norm}}\) 为 \(1.8\times 10^{-4}\)，都出现在 MPT。range finder 改从无种子的进程流抽样，而不是固定种子，使 MPT 上一个 \(S\) 移动了 \(4.7\times 10^{-4}\)。这些漂移没有改变任何已计数的判决。已发表的原始分计数与这次重算的整数一致。

两块合成网上的不变性边界：\(J^{\star}\) 是 Procrustes disparity 对两块的平均。FVU 是取指数之前的 \(\phi\)。Identity 是相对 \(hQ\) 的最大绝对误差。特征空间行没有前向。合成矩阵低于 500 截止，这些拟合使用全 SVD。数字见正文实验 B 的两张表，与英文表逐行相同。

## 分数在何处不变

预归一化残差块包含均方根归一化、残差写回，以及读取或写回残差流的线性映射。若有旋转位置编码，它加在读映射之后。\(h\) 表示一行激活。对 \(Q\in O(D)\)，右作用 \(h\mapsto hQ\) 在按下述方式延伸到权重时，是该块的计算 intertwiner。

1. 若 \(Q\) 是坐标置换，则每个归一化增益随 \(Q\) 置换，每个读矩阵 \(W\) 换成 \(WQ\)，每个写矩阵换成 \(Q^{\top}W\)。不需要折叠。
2. 若 \(Q\) 是其他正交矩阵，先把每个增益折叠进随后的读矩阵，并把增益换成常向量 \(1\)。再做同样的读、写替换。未折叠的非常数增益不在本陈述内。
3. 两种情形都把输入嵌入换成 \(EQ\)，并且每个探针都乘同一个 \(Q\)。变换后网络的扰动输入是 \((e+\sigma\varepsilon)Q\)，不是 \(EQ+\sigma\varepsilon\)。

在这三条前提下，精确算术把每个块输出都右乘同一个 \(Q\)。各云自己的主成分分析再接 AOPP，吸收这个作用。变换云的分数与原分数相差一个正交的 \(d\times d\) 矩阵，由 \(R\) 拟合。这个吸收不需要对角 \(s\)。于是 disparity、FVU、\(S\) 和 \(S^{\mathrm{norm}}\) 都与一朵云同自身的比较一致。这就是这里声称的计算不变性。

前提在一个两块合成网上检查：宽 32、四头、旋转位置对、SiLU 门、归一化 \(\varepsilon=10^{-6}\)、尺度 \(2\times 10^{-3}\) 的 32 个探针、四条 token 序列，用八个成分和全 SVD 打分。自比较 FVU 至多 \(2.6\times 10^{-30}\)。前三行是上述前提，其中包括权重检查所用的那类块对角正交矩阵。第 4 到第 9 行每次去掉一条前提。第 10 到第 13 行把映射作用在已采集张量上，不重跑网络。特征空间置换或旋转被吸收。特征空间对角不被吸收。中心化云的各向同性收缩被吸收，因为它在任何基里都是标量对角。这个探针尺度上的坐标双曲正切在云上接近恒等。它不能作为大型非线性平滑器的证据。

算术前提属于陈述本身。折叠正交 intertwiner 的一次 float32 前向把激活至多移动 \(2.1\times 10^{-6}\)。用八个成分和全 SVD 打分时，该算术的平均 FVU 为 \(3.9\times 10^{-10}\)。一次 bfloat16 前向留下的激活均方根误差为 \(1.1\times 10^{-2}\)，云的均方根为 0.74。同一种打分对一次 bfloat16 前向给出平均 FVU 0.196，\(S^{\mathrm{norm}}=0.822\)，\(S=0.999\)。置换是下标映射，因此不在 \(Q\) 内部付出稠密 bfloat16 乘法。在已存的 Llama-2 chat 张量上，采集到的权重置换云与干净 chat 云的种子 0 通道置换相比，prompt 0 的相对均方根为 \(2.54\times 10^{-3}\)，八条提示为 \(2.82\times 10^{-3}\)，最大绝对条目为 2.0。同一比较相对未置换云，以及相对特征空间正例所用的种子 1 置换，相对均方根都是 1.41。部署的置换是该 bfloat16 残差意义下的 intertwiner。它不是逐项恒等。

边界表也说明 \(S\) 看不见这条边界。探针不旋转的一行里，\(S\) 停在 0.997，FVU 达到 0.778。合成云能量小，绝对 \(J^{\star}\) 只有几千分之一，于是 \(S\) 饱和。\(S^{\mathrm{norm}}\) 里的分数不饱和。

## 单冒充者裕度与注册划分

注册比较不直接对 \(S\) 取阈值。负例池中一个模型是锚点 \(a\)，另一个是留出冒充者 \(u\)。第三个模型 \(x\) 在提示 \(p\)、种子序号 \(k\) 上的、只含位置项的单冒充者 T-norm 是裕度

\[
m_k(x;p)=S(x;p,k)-S(a;p,k).
\]

锚点是一个模型，裕度的分母里没有队列尺度。阈值是留出冒充者在校准种子上的裕度最大值

\[
t(a,u)=\max_p m_0(u;p),
\]

种子序号 0 是生成器种子 123。当 \(m_k(x;p)\ge t(a,u)\) 时，测试把 \(x\) 标成正例。平局算正例。种子序号 0 不重复用于假阳和召回计数。种子序号 1 和 2，即生成器种子 1123 和 2123，是评估划分。曲线下面积使用全部三个种子，它不是接受检验。

一个方向通过，当且仅当每个评估种子上两个接受组的召回都至少为 0.90，且汇集假阳率至多为 0.10。两组分别是三个剪枝模型，以及由微调、残差置换、特征空间置换、特征空间对角缩放和深度削减组成的五模型组。中文续训导数被打分，但不进入任何一组。五模型池里其余三个负例不进入该方向的假阳计数。校准裕度的线性插值 0.95 分位数与最大值阈值一起存储，它不是工作阈值。

这个划分不是 split-conformal 检验。对 \(n_c\) 个可交换的校准分数和一个可交换的测试分数，当测试分数超过校准最大值就报警的规则，在连续分布下有有限样本界

\[
\mathbb{P}\bigl(m_{\mathrm{test}}\ge \max_i m_i\bigr)=\frac{1}{n_c+1},
\]

若 32 条提示是可交换样本，这里是 \(1/33\)。三件事实使这个等式不成立。校准分数和评估分数是同一 32 条提示的不同种子，测试样本不是新提示。固定种子上的提示裕度彼此不可交换：探针文本的长度、语言和领域不同，一条难提示就把 \(t\) 定给所有其他提示。存储的 0.95 分位数是线性插值的次序统计量，不是 conformal 秩 \(\lceil(n_c+1)(1-\alpha)\rceil\)。子空间小节里的假阳率是评估种子上的计数。它们不是那个有限样本界。

四基座表使用同一块求解器的另一种读出。它们用 \(S^{\mathrm{norm}}\)，在负例池的每一个有序对上形成裕度，再对这些对平均曲线下面积，以及留出裕度 0.95 分位处的真阳率。那个分位数不是最大值阈值，那些表也不是 20 方向门控。把其中一个数说成另一条规则的输出，就与实现矛盾。

算法对应英文 Algorithm：一朵已承诺的云和它的两个相似度。\(S\) 是注册的 20 方向标量。\(S^{\mathrm{norm}}\) 是四基座标量。步骤是：按提示和种子重播种；第 0 次取干净嵌入；其后 127 次各加一份与嵌入同形的 bfloat16 正态；若存在置换承诺，就按该下标置换 128 次抽取；前向并在四个块输出上对 token 取平均；每个模型在自己的 \(512\times D\) 堆叠上拟合一个八成分 PCA；每个存储块从 \(R=I\)、\(s=\mathbf{1}\) 运行至多 100 步的 AOPP，记录 \(J^{\star}\) 和 FVU；返回 \(S\) 与 \(S^{\mathrm{norm}}\)。

## 有意不声称的内容

分数是成对、按槽位对齐、八维的 AOPP disparity，对四个块槽取平均。注册云上的子空间步是默认形状规则选中的、未设种子的 randomized range finder，交替在从单位阵出发的 100 步停止。残差正交 intertwiner 的计算不变性要求嵌入和探针乘同一个矩阵，归一化增益被折叠或被置换，并且只到实际使用的算术为止。正对角、留在未旋转基里的探针，以及不动嵌入的旋转，都在该陈述之外。CRN 只在 token 长度和宽度都匹配时耦合两朵云。注册阈值是只含位置项的单冒充者 T-norm，再加上一个留出模型在一个种子上的最大值。它不是队列 T-norm，不是绝对的发布时截止，也不是 split-conformal 有限样本界。
