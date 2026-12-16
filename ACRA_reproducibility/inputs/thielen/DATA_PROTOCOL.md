# N2-public-server：协议 B 输入 + 协议 A 隔离

本轮冻结时间：2026-10-13，任何目标评分前。独立输出目录，旧 N1 输出不用于本实验。

输入：官方 NEMAR 1.0.5 Thielen2021 原始 GDF 和 trainlabels.mat，30人、20类、每人5块。
8官方通道，连续run执行 MNE FIR 1–60Hz、零相位，保留512Hz。
每条原始试次 onset 开始保留2150点（4.19921875秒；通常简称4.2秒），取两个码周期。
缓存无EA；码本官方顺序。滤波器实际长度、版本、标签/GDF哈希与onset写入manifest。
零相位连续滤波是离线协议，不声称因果在线。

30折LOSO。每类k=1/3，支持块1/1–3；查询固定块5，块4作为gap不用。
每次拟合EA只接收对应支持EEG，迹正则1%，然后应用到support和query。
查询按自身试次归一化，禁止用查询批次协方差做适配。
训练池也仅块1–3，以免query块5参与源初始化白化；源元任务query标签允许用于训练损失。
零标注（source_zero）仍使用无标签support EEG拟合EA，不称完全无校准。
本轮不报告完全zero-calibration，source_zero明确代表仅不使用目标标签训练分类器。
官方类别标签无需目标相关置换；不将真实query类别对应码输入模型。

元学习：同一42维onset/offset响应核、两次码周期。三规则balanced_supervised /
balanced_adapt_only / balanced_meta，160步AdamW .005、wd .001、anchor .01、clip5。
内部适配lambda=.1；源内5组留人选step={0,40,80,120,160}与lambda={None,.01,.1,1,10}，
按29个held-source被试等权聚合，各k选参，再全部29源重训。匹配监督同数据暴露。
闭式适配和余弦充分统计量向量化须经原始函数前向、梯度和完整160步源侧复核。

公开代码基线：PyntBCI1.9.0 duration/contrast两事件设置及eCCA；meegkit0.2.0 TRCA和ensemble TRCA。
duration/contrast是同一算法的选项，不是两篇论文。rCCA作者少样本例子encoding_length=.3、
onset_event=True、gamma_m=.1，其余默认；源码与wheel字节验证。
TRCA作者文档三滤波器组保持不变，属于模型内部滤波，与共同输入1–60Hz分开报告。
两个源被试上发现文档第一子带(6–90Hz)在512Hz使用官方ba滤波数值失稳（输出约1e46），不能有效评分。本轮保留其失败诊断，同时增加官方TRCA类的可配置单子带pass=(1,60)、stop=(.1,100)，源码不修改，单独命名singleband；源侧验证Chebyshev阶数5、最大极点0.998713、输出增益0.896，未依据目标准确率选参。官方文档配置滤波增益>1e6时记录failed，禁止把异常预测评分为低准确率。加入该检查之前的未评分预测封存并全部重跑。
k1无类内试次对标unsupported，不用PCA替换。失败记录为failed而非unsupported。
本轮不纳入本地code_rCCA_1/3或本地提取LK_EEGNet_CE。
Miao TTCA公开构造默认与作者classification_recon配置两组，无修改作者源码；
内部140ms丢弃与滤波器组如实标注，不是原论文单闪校准任务复现。

深度架构：Braindecode1.8.1 EEGNet、EEGNeX、CTNet、EEGConformer、ShallowFBCSPNet、Deep4Net默认结构，
GREEN GitHub作者固定commit代码。逐折28源训练、1源验证、1目标；
800步、batch32、lr=.001、wd=.001、clip5、固定seed=71+target。
AdamW，源选160/400/800×支持适配0/5/20步，适配lr1e-4。
源训练EA从源support块1–3计算；验证和目标EA按各k的support独立计算。
架构不改源码。GREEN仅调用作者get_green，参数按作者实际可运行配置核验，非GREEN+对齐论文原实验。
冻结EEGPT等此前仅在Castillos运行的方法另列适用性，不把旧分数混入新表。

所有成功模型需完整30折才汇总。方法失败不替换、不选择成功子集报告均值。
全量预测审计与目标隔离、query污染、批次不变性核验后统一评分；禁止中途查看目标性能调参。
准确率、macro-F1、ITR窗口/窗口+1秒，以及每类k对应20/60条支持预算。
逐被试先聚合；随机训练seed不是新增被试。配对bootstrap和符号翻转检验，Holm校正预定对比。
不根据目标结果修改协议、模型、超参或决定纳入哪种算法。

服务器：/home/beautycube/chenneng/cvep_n2_public_20261013，cvep环境；项目依赖优先隔离于vendor目录。
保留既有任务；显存不足时深度训练等待，不抢占或终止他人任务。

本轮来源锁定在PUBLIC_SOURCES.json；全部公开库Python文件与wheel逐字节核验，GitHub文件按固定commit下载并核验SHA256。270个独立方法折次文件全部完成后重放与评分。预处理缓存复用相同原始输入，目标预测和模型权重全部重新产生，不复用旧预测。
