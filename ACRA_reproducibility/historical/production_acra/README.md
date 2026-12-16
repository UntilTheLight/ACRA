# ACRA / ACRA-CF 论文算法源码

服务器为 `cn@47.96.153.201`。本目录按服务器实验目录保留原文件名及字节内容。每个文件的服务器路径、实际解析路径和 SHA-256 均列在 [SERVER_MANIFEST.json](SERVER_MANIFEST.json)。

## 代码入口

| 用途 | 文件 |
| --- | --- |
| 论文部署推理 | [cvep_tnsre_completion_20261111/decoder.py](cvep_tnsre_completion_20261111/decoder.py)，`Decoder.fit` 处理校准，`Decoder.score` 给候选码评分，`Decoder.predict` 输出分类 |
| 闭式响应更新和匹配度量 | [cvep_n3_prior_fair_20261030/model.py](cvep_n3_prior_fair_20261030/model.py) 的 `adapt`、`metric`、`predict` |
| 论文有 EA 的公开队列实验 | [cvep_n3_weighted_source_training_20261105/run.py](cvep_n3_weighted_source_training_20261105/run.py)，配套 [model.py](cvep_n3_weighted_source_training_20261105/model.py) 和 [frozen_plan.json](cvep_n3_weighted_source_training_20261105/frozen_plan.json) |
| 论文无 EA 的公开队列实验 | [acra_no_external_ea_20261214/code/run_acra.py](acra_no_external_ea_20261214/code/run_acra.py)，`Fold.fit` 分别生成两个变体的源先验 |
| 十个自采 session 的无 EA 评测 | [acra_no_external_ea_20261214/local_acra/replay_local_acra.py](acra_no_external_ea_20261214/local_acra/replay_local_acra.py) |
| 自采录制 50 Hz 陷波对照 | [cv100_acra_notch_diagnostic_20261212/diagnose_notch.py](cv100_acra_notch_diagnostic_20261212/diagnose_notch.py) |
| 论文的固定配置消融 | [cvep_n3_final_claim_20261106/run.py](cvep_n3_final_claim_20261106/run.py) |

有 EA 主实验中，`archived_lag` 对应论文中的 **ACRA**，从已归档的 `lag_meta` 源训练状态载入；`weighted_ridge` 对应 **ACRA-CF**，在加权响应空间做闭式源先验拟合。两个变体共用支持集闭式校准和查询评分。历史 `cvep_n3_paper_package_20261105` 下的 `decoder.py` 和 `predict.py` 是另一套便携导出，论文的正式部署实现对应上表第一行。

## 核对与本机运行

- 53 个服务器源码和相关配置文件均通过 SHA-256 校验，38 个 Python 文件通过语法解析。
- 有 EA 的主实验 `run.py`、`model.py`、协议和冻结计划哈希与服务器结果回执一致，覆盖 Thielen2021 的 30 折及 CastillosCVEP100 的 12 折。
- 无 EA 主实验入口与论文冻结记录中的哈希一致，正式 `decoder.py` 与本机论文复现包中的部署代码逐字节一致。
- 服务器脚本保留了 Linux 绝对路径及历史阶段依赖。完整重跑需要对应数据、历史状态、结果回执和运行环境。本目录是源码快照，未移入脑电数据、模型权重或凭证。
- 本机复现入口、依赖说明和推理样例在 [论文复现包](../tnsre_template_header_20261119/ACRA_reproducibility_v20261214.zip)。

服务器原始文件仍保留。
