# 主模型源训练配方核对（R1-W1 / EIC-W2）

结论：现有归档足够补全文中源数据角色、损失和采样定义，不需要仅因这两项报告缺口重训。新增只读核对覆盖 **42 外折、252 个拟合角色、756 个种子初始化**；完整梯度训练未重跑，不能将本核对叫新队列确认。

## 哪个模型进入主表

当前主表 ACRA 是 `n3_temporal_noise_20261105` 的 `noise_cosine_selected`，不是 weighted-domain 重训练结果。它保留 `n3_prior_fair_20261030` 的 `lag_meta` 第160步状态（H、logp、logw），内层状态来自 `n3_zero_angular_20261104`，再由源重复试次估计的时间算子变换 EEG 与设计。部署的 strength/mix 用五组 held-source 选择；k=0 固定不做目标响应更新。

链条证据：

- `n3_temporal_noise_20261105/snapshot/run.py:29–30`：校验 angular/fair/matched 的外层角色相同。
- 同文件 `:94`：读取对应 inner role 的 `lag_meta160`；`:113` 读取 fair 外层状态。
- `n3_prior_fair_20261030/snapshot/run.py:53` 附近固定索引4（160步），不是重新挑 outer 最优checkpoint。
- `tnsre_completion_20261111/export_validate.py:27–36`：独立部署包使用 fair 状态、temporal choices/weights、angular source EA，重构 source references。
- `source_state_chain_audit.json`：四层归档checkpoint哈希有效，全部 inner/outer 源成员一致；实际状态逐张量相等；160步源抽样计划逐项相等；部署选择等于保存整数网格的第一个 argmax。

## 每个拟合角色使用哪些观测

以下规则适用于每一 outer source role 和五个 inner source role，只更换允许的源被试集合 S。当前 outer target 永远不在 S，inner held-source 也不在对应 S。

| 用途 | Thielen2021 | CastillosCVEP100 | 对齐与加权 |
|---|---|---|---|
| 响应初始化 Hinit | 每源块1–3，60试次 | 每源块1–9，36试次 | 各源本人早期块估计各自EA；此时没有时间算子L |
| 源训练episode Support | 每类前1或3试次，即块1或1–3 | 同左，各4或12试次 | 该源当前Support估计EA，应用于其Support及episode Query |
| 源训练episode Query | 该源块5，20试次 | 该源块11–15，20试次 | 这些是源被试的训练标签，不是outer target Query |
| 源残差统计 G/B/XX | 每源块1–3，60试次 | 每源块1–3，12试次 | 每源这3块自己的Support-EA；按源等权平均；部署时重算经过L的统计 |
| 零校准共同EA w0 | 每源块1–3的归一化协方差 | 每源块1–9的归一化协方差 | 源协方差先等权平均，再做regularized inverse square root |
| 时间噪声谱 | 每源块1、2，同官方类标签配对，共40试次 | 每源块1、2，同官方类标签配对，共8试次 | 用当前角色共同w0对齐，估计差分谱，跨源/类/通道等权 |
| held-source选择 | 五组source participants，各自在k下使用其Support/固定Query | 同左 | 拟合角色排除该held组；每被试先平均3种子，之后各被试等权 |
| outer重拟合 | 所有29名源重新拟合上述状态和算子 | 所有11名源重新拟合上述状态和算子 | 同配方固定160步，部署只使用source-selected strength/mix |

Guard块4/10不参与这里的主模型初始化、训练episode、参考或PSD。源块5/11–15用于源训练是允许的，因为outer测试者不同；不能把“源本人Query角色”误写成目标Query标签用于训练。

由此还须区分“所有源拟合接触过的不同观测”与“梯度损失直接用到的观测”。主模型总unique exposure是Thielen80/source、CV56/source，与神经source bank数量可以相同；CV的episodic CE只涉及块1–3及11–15，共32/source，块4–9只进入初始化与共同source-EA。主表weighted ridge的80/32初始化不等于主模型60/36早期初始化，这个最近对照不能叫严格同初始化的纯组件消融。

精确样本成员已输出 `thielen_source_observation_ids.json` 和 `cv100_source_observation_ids.json`。这些清单列出每名被试全部角色候选trial IDs；每折真正允许成员由被试排除规则与role清单取子集。

## 精确训练目标与采样

令 S 是当前拟合角色源集。先对每源早期块分别求时间平均的 G_s、B_s，然后被试等权平均，初始化

`Hinit=(mean_s G_s + 0.1 I)^(-1) mean_s B_s`。

训练参数为 H、通道logits u（8个）和延迟精度logits v（42个）；u/v初始为0。

每seed独立 NumPy `default_rng(seed)`，160步每次从S无放回抽 `min(4,|S|)` 被试（不同step可重复）。第1、3、…步k=1，第2、4、…步k=3。**每步只重抽被试，不随机重抽或重划分试次。** episode的Support与Query始终为上表规定块。

每个源episode中：

- Pool = Support ∪ episode Query。
- CEpool 对各抽中源的Pool试次取一个平均交叉熵；使用未更新的H，对应Support残差度量（mix=.5）。
- CEadapt 对各抽中源的episode Query试次取一个平均交叉熵；使用以lambda=.1、learned P闭式适配后的H_s，残差度量也在更新后的H_s下重算。
- 所有score是 **10×归一化加权相关**，进入交叉熵；两个CE系数均为1，不再除2。
- `loss = CEpool + CEadapt + .01*mean((H-Hinit)^2) + .01*mean(u^2) + .01*mean(v^2)`。
- `mean`分别按自己的张量元素求均值；AdamW lr=.005、weight_decay=.001，global grad norm clip=5，160 updates；固定种子71/172/273。

最终state是第160步，不执行基于outer准确率的checkpoint选择。时间算子是在源状态拟合之后应用；完整状态训练时没有先乘L。文中若将Hinit称作“weighted initialization”，需要标明这是另一个matched experiment，而非这个主模型。

## 精确源码定位

- `n3_lag_loso_20261029/snapshot/screen.py:21–43`：实际 `lag_meta` loss与optimizer；`:63–65` 抽样；`:67–81` held-source网格；`:94–115` inner/outer fitting。
- `n3_third_dataset_20261029/snapshot/screen.py:21–43`：CV100相同目标；`:63–65`相同schedule。
- `server_n3_ablation_20261019/run.py:38–46`：source roles/早期块；`:50–73` 源初始化统计、episode Pool/Query和source refstats。
- `server_k02_20261016/extend.py:30–57`：trial norm、EA、Thielen reference与episode块。
- `n3_third_dataset_20261029/snapshot/dataset.py:16–19`：CV Support/Query索引；`:42–56` source-bank/reference/episode；`:69` N3初始化必须early=True，因此36试次，不是neural的56试次。
- `server_ricker_20261016/metric_ops.py:9–20`：sufficient statistics及batch；`:41–46` score温度10。
- `n3_lag_ablation_20261029/snapshot/model.py:42–58`：P映射及闭式适配/残差更新。
- `n3_temporal_noise_20261105/snapshot/run.py:33–46`：PSD源配对；`:54–65` 每源首3块参考；`:86–106` source-only selection；`:113` frozen outer state。
- `n3_temporal_noise_20261105/snapshot/model.py:15–29`：噪声谱平滑、floor、设计能量归一化和FFT变换。

## 本次新完成的核对

1. `audit_source_state_chain.py`已真实执行，通过42折归档哈希、756组inner/outer状态复制和schedule、源/held排除与grid选取核对。
2. `rederive_source_observations.py`已真实执行；从哈希验证过的processed EEG重构全部252角色Hinit、共同EA和源参考。最大H误差7.86e-7，参考统计8.35e-7，共同EA3.02e-14，均在明确容差内；756个种子初始化通过。
3. 这次不是训练重跑；没有源优化replay，也不是新数据验证。不应把“无源/目标泄漏”的范围扩大到未执行的全部训练栈，但目前没有发现需要重跑的具体排除错误。
4. `original_training_provenance.json`另核对42折最原始Thielen/CV `screen.py`、loader、equations及upstream runner哈希，并与compact重用的result/checkpoint哈希连接，全部通过。原始训练配方的源码与结果记录一致，而非只读同名现行脚本后作推断。

## 审稿修复判断

源配方主缺口可以由上述规则和小算法框修复。无需补一个新模型或重复全部LOSO。若作者仍想主张某额外源训练组件显著优于weighted prior ridge，应由最近对照的操作差异审计决定是否需要一项定向matched控制；不从这里推断该增量。
