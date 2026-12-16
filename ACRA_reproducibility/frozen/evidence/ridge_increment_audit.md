# ACRA 与 weighted prior ridge 的增量核对

审计日期：2026-11-15。范围：本地主稿、保存的生产代码、42 折回执、规范汇总和逐被试统计；未修改历史代码或结果，未进行新的训练。本文件不是独立数据确认，也不声称完成新的文献优先权核验。

## 1. 主表中的两行实际是什么

- **ACRA**：`n3_weighted_source_training_20261105` 中的 `archived_lag / selected`。该分支直接加载先前未加时间权重时训练的响应状态，再使用源数据估计的时间算子。它对应时间实验的 `noise_cosine / selected`。
- **Weighted prior ridge**：同一实验中的 `weighted_ridge / selected`。这是本研究构造的普通岭控制，不是一个有外部作者和论文名称的独立公开算法。它在加权设计和加权 EEG 上直接求解源岭回归，以单位响应精度和单位通道权重部署。
- 主表 ACRA **不是** `weighted_lag`。后者是在加权空间重新进行适配感知源训练的另一个完整控制。

代码证据：`n3_weighted_source_training_20261105/run.py:54–58`；`model.py:4–10`；`n3_temporal_noise_20261105/run.py:113`。42 个回执均为 complete，30/12 折完整，各自存储的审计标记均为真；`baseline_max_score_error` 全部为 0，即本阶段 ACRA 分支与保存的时间实验输出逐项一致。这里是回执和输出一致性核对，不是重放全部源训练。

## 2. 哪些相同，哪些不同

| 项目 | 主表 ACRA | 主表 weighted prior ridge | 如何解释 |
|---|---|---|---|
| 事件–延迟设计 | 相同 | 相同 | 固定刺激设计，不是新求解器对照 |
| 时间算子 L | 同一训练角色的源数据算子 | 同一算子 | 与目标 Query 无关 |
| 目标 EA 权限 | k=0 源统计；k>0 仅 Support | 相同 | 同一归纳部署权限 |
| 源参考与 Support 二阶矩 | 共用同一准备函数 | 相同 | 残差最终依赖各自 H，数值不必相同 |
| 源 H0 | 未加时间权重时训练，部署时冻结 | 加权空间普通岭拟合 | **不共享加权初始 H** |
| 源拟合观测及测度 | 归档源初始化与判别训练配方 | schedule-weighted pool/query 正规方程 | 主行不是单因素元学习消融 |
| 目标响应精度 P | 学得的正对角矩阵 | 单位矩阵 | k=0 不执行目标响应更新 |
| 通道权重 | 学得的 8 个 logits | 8 个零 logits，即单位权重 | 同时影响评分度量 |
| 部署评分与候选网格 | 同一函数；3 个 mix；正 k 的 5×3 网格 | 相同函数和网格 | 各方法分别由 held-source 选值，不强制选中相同值 |
| 外层 Query | 只评分 | 只评分 | 不能参与源拟合、EA、残差估计或选参 |

共同部署代码：`run.py:30–44,66–95`；`model.py:6–10`。源状态区别：`run.py:54–58`。网格为 lambda∈{disabled,.01,.1,1,10}、mix∈{0,.5,1}；k=0 只选 3 个 mix，全部源训练固定最终 160 步，不在主 ACRA 配方重新选择 checkpoint。

**需要修订的正文错误**：现有主稿 `main.tex:194` 的 “using common weighted initialization” 不能用于主表 ACRA 与 ridge 的关系。这个描述仅适用于本轮重新拟合的四个加权控制。

## 3. 普通岭控制的精确定义

对一个源人物及一个 k∈{1,3} 任务，先在该任务 Support 上拟合 EA，将同一变换应用到该人物的 source-query。两者均是训练角色内可用的有标签源观测。再对 EEG 和设计应用同一 L。

每个任务的回归矩为：

`G_task = .5*(G_pool + G_query)`，`B_task = .5*(B_pool + B_query)`。

每个 G/B 内部先按其试次×时间数归一化；pool=source-support 与 source-query 的并集。对 160 步人物/k 采样计划中的所有出现次数平均，得到 Gbar/Bbar。每步最多 4 名源人物，不放回采样，k=1/3 交替；3 个种子为 71/172/273。

`H_ridge = solve(Gbar + .1 I, Bbar)`。

因此它不是对每个独特源试次赋相同权重的简单 pooled OLS，也不是完全无随机性的基线：种子改变采样计划，继而影响源 H。

目标适配均使用同一已有形式：

`Hs = H0 + solve(Gs + lambda P, Bs - Gs H0)`。

P=I 时，这是中心位于 H0 的普通岭回归。ACRA 的 P 是正对角矩阵。残差度量随后用最终 Hs 重算；当前主 ACRA 不是对 H 与通道度量共同最优化到收敛的联合求解。

实现：`run.py:17–22,37–58`；`n3_prior_fair_20261030/model.py:5–11,22–36`。独立 float64 NumPy 重建记录 `initialization_verification.json` 覆盖 42 折、756 个内外层/种子初始化，最大 H 误差 1.614e-7。该审计只覆盖初始正规方程和计划，不覆盖全部 AdamW 源训练的独立重放。

## 4. 当前实际差异和统计范围

下表采用 `paper_assets/canonical_summary.csv` 的 `stage=weighted_fit, alignment=EA, arm=selected`，均为种子先在被试内平均，再在完整队列平均的 Accuracy (%)。

| 数据集 | 方法 | k=0 | k=1 | k=2 | k=3 |
|---|---|---:|---:|---:|---:|
| Thielen2021 | ACRA (`archived_lag`) | 75.50 | 91.67 | 93.44 | 94.56 |
| Thielen2021 | Weighted prior ridge | 73.28 | 93.06 | 92.94 | 93.89 |
| CastillosCVEP100 | ACRA (`archived_lag`) | 92.22 | 94.17 | 97.78 | 99.17 |
| CastillosCVEP100 | Weighted prior ridge | 90.00 | 93.89 | 97.36 | 97.50 |

主稿保存的配对差异范围为 Thielen −1.39 至 +2.22 个百分点、CVEP100 +0.28 至 +2.22 个百分点；八个配对 95% 区间均跨 0。准确率高低不能被改写为 ACRA 显著优于该岭控制，也不能被当作等效性或非劣效性证据。

配对源：`tnsre_completion_20261111/result_figures_20261112/manuscript/data/locked_replay_ridge_replayed_contrasts.csv`。旧 `METHOD_DIFFERENCE.md` 内的 73.78/92.44 等数字不是本主表规范值，不能复制。

## 5. 已有的真正匹配控制

以下四个分支均已完整运行 30+12 折：`weighted_ridge`、`weighted_supervised`、`weighted_meta`、`weighted_lag`。它们共享加权初始化、源观测、时间算子、种子计划和选参网格；训练分支固定 160 步。

- Ridge：普通源回归，H=初值、P=I、通道权重=1。
- Supervised：训练 H 与通道 logits；source-query 在未作响应更新的 H 上分类。
- Meta：训练 H 与通道 logits；source-query 在适配后 H 上分类，P=I。
- Lag：同 Meta，同时训练正对角 P。

两个判别损失均为 pooled CE 与 query CE 之和，并有相同 .01 正则；由于两项的评分位置不同，初始化测度只用于匹配其输入使用和任务采样，不应声称其回归损失等于交叉熵。

零校准均值依次为：Thielen 73.28/74.83/74.89/75.06；CVEP100 90.00/92.36/91.81/91.81。预先声明的两个 episodic−supervised 对比×两个数据集构成 Holm-4 家族，调整 p 均为 1。证据支持在紧凑响应表示下多种源训练方式均能工作，不能把主收益归因于已验证的元学习优势或特定延迟精度优势。

来源：`analysis/primary_k0.csv`、`paper_assets/canonical_summary.csv`、`model.py:12–28`。配对统计单位是被试，3 个种子不是独立被试。

## 6. 关于 source exposure 的审阅提示

现有观测清单核对表明：加权控制在 Thielen 每名源人物使用 80 个独特观测、CVEP100 使用 32 个；原归档响应初始化分别用 60/36 个。单独的 source-recipe 审计进一步核实，原归档梯度 episode 分别使用 80/32 个；将初始化和梯度 episode 的观测取并集，原归档完整源配方使用 80/56 个。神经源训练库同样分别使用 80/56 个。源残差与最大 support-EA 则分别用 60/12 个。这些数字分别指向不同角色，不能统一写成“所有方法完全相同 source trials”。这不等于目标 Query 泄漏；本条是源拟合配方的透明性问题。具体试次标识及新增重构验证参见 `source_recipe_audit.md`。

来源：`source_exposure_verification.json` 及 `source_exposure_audit.py`。神经比较与响应比较可共用目标权限，但 source-observation recipe 并不全部相同。

## 7. 对论文主张和补实验的建议

可明确主张的贡献是：在严格归纳的零/少校准 c-VEP 中，使用同一个小型刺激→多通道响应参数化生成全码本模板；少量 Support 对共享响应作源锚定修正；并通过普通岭、匹配源训练和更新空间实验分清紧凑响应转移与额外学习配方的作用。这里的新增价值是明确的任务组织、实例化和系统验证，不能把普通岭、GLS、EA 或可微闭式解单独称为首创。

已有文献边界记录承认 reconvolution、PyntBCI 的响应先验/闭式更新、Miao 的响应重建/迁移以及 R2D2/ALPaCA 的可微岭训练均有先例。该核对支持精确写清差异，未证明所有近邻均不存在相同形式。

**本轮修稿不必仅为上述纠正文案而重复 42 折训练。**已有四个完整匹配控制足以支撑有边界的源训练结果。若要进一步声称“ACRA 中学习 P 本身提高准确率”，还需在冻结相同 H、logw、L 和匹配统计的前提下比较 learned-P 与 I，且预先固定选参和统计家族；主表 ACRA−ridge 不能代替此实验。若不作这项因果主张，正文应使用已有匹配控制，避免无目的添加训练。

机器可核对的输入哈希与概要：`ridge_increment_evidence.json`。
