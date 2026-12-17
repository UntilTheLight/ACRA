# 对照模型的上游版本

以下版本记录用于定位第三方实现。它们需要在各自的环境中安装，并接入与主模型相同的外层 LOSO、源内验证和目标 Support/Query 分工。此目录的直接训练入口适用于 ACRA 和 ACRA-CF。

| 方法 | 上游版本与协议设置 |
| --- | --- |
| EEGNet、EEGNeX、CTNet、ATCNet、Deep4Net、EEGConformer | [Braindecode 1.8.1](https://pypi.org/project/braindecode/1.8.1/)。卷积模型用 AdamW，源训练快照为 0/40/80/120/160/400/800 步。EEGNet full FT 使用 71/172/273，其他列出的家族使用 71。 |
| HEEGNet | [官方代码](https://github.com/fightlesliefigt/HEEGNet/tree/5ad0df23f802db8402b734ff2cd4f2a4ab4c93b9)。使用 float64、官方训练器和 Support 域统计更新。 |
| c-VEP EEGNet LN+SE | [官方代码](https://github.com/Hazarzi/cvep_eegnet/tree/ba11d69b60f76064edea4e4613c79f2ebea27ad4)。同时启用 LN 和 SE。 |
| TimesNet | [Time-Series-Library](https://github.com/thuml/Time-Series-Library)。历史 `models/TimesNet.py` SHA-256 为 `fcccb0a4558eb967d760f357fa7541b38d473e3bb3ba31fd3306f1c78d5b15a3`。验证与测试推理使用 batch size 1。 |
| GREEN | [官方代码](https://github.com/Roche/neuro-green/tree/b9c2a90b8ec62127ab264f44a74f3c91bd4933dd)。五个小波、八个通道、0.4 s 核，hidden `[32]`，BiMap `[8]`。 |
| SPDNet | [官方代码](https://github.com/sebVelut/Protheus_PHD/tree/56f447e30ccbabc7c3e79301ba710c2c0dfb6f96)。使用 `[8,6,4]` 和 trace-scaled 1% ridge 协方差，RiemannianAdam。 |
| MCBCS | 独立实现。每类一个二分类孪生编码器，63 维嵌入，源快照 10/20/30 epoch，目标分类用 Support 类原型。 |
| Miao TTCA | [作者代码](https://github.com/Miao-yining/few-shot-c-VEP-BCI/tree/8bbd0574efd8ac41541d76d0af4d7c734034ec13)。同协议比较采用 SOS 滤波、0.14 s 时延裁切，`tmax=.16`，`n_band=2`，`bandmethod=3`，`jitter=1`，`filterlearn=False`。`k=0` 用源被试早期 block 拟合，`k>0` 用目标 Support。 |
| Public TransferLCMV | [公开实现](https://github.com/rahimipour-meysam-NeurIPS/cvep-calibration-free-transfer/tree/0b609a179c80b9584dcbda96cb3890caf3da1fc9)。使用 Ledoit–Wolf 协方差、伪计数 `tau=4`，对已应用指定 EA 条件的输入向解码器传入单位变换。 |

神经对照的源试次是 Thielen blocks 1–3、5，以及 Castillos blocks 1–9、11–15。每组源验证先保留训练侧设定的快照，再用该组被试平均准确率选定每个 `k` 对应的训练快照和适配设置。EEGNet full FT 搜索适配学习率 `0.0001/0.001` 和 `0/5/20/50` 步，其他普通神经对照的 Support 梯度更新使用 `0.0001` 和 `0/5/20` 步。HEEGNet 使用域统计更新。各架构的来源与第三方许可随上游项目发布。
