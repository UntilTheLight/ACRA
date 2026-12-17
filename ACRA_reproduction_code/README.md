# ACRA 复现代码

这个目录提供 ACRA 和 ACRA-CF 的公开数据复现流程，包含 Thielen2021 与 CastillosCVEP100 的下载、预处理、严格嵌套 LOSO、预测和汇总。每套数据均可独立运行有外部欧氏对齐（EA）和无外部 EA 两种设置。

## 安装

以下命令从本目录执行，使用 Linux 和 Python 3.12。将数据和运行产物写入同级的 `acra_runs/`。CPU 可以完成训练和推理，CUDA 可用于加速训练。

```bash
python3.12 -m venv ../acra_runs/venv
source ../acra_runs/venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1
python -m pip install numpy==2.5.2 scipy==1.18.1 mne==1.12.1 pymatreader==1.3.1 threadpoolctl==3.6.0
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

使用 CUDA 时，从 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 选用与驱动兼容的 CUDA 版，并将训练命令中的 `--device cpu` 改为 `--device cuda`。Castillos 原始 EEG 转换使用以上 Linux 数值环境，以便通过精确浮点数组校验。Thielen 在 Windows 上另有已验证的 Python 3.12.5、`pymatreader==1.2.3` 路径，其余预处理版本相同。

## 下载并转换公开 EEG

```bash
python preprocessing/download_raw.py --dataset thielen --output-dir ../acra_runs/raw/thielen
python preprocessing/raw_to_npz.py --dataset thielen --raw-root ../acra_runs/raw/thielen --output-dir ../acra_runs/inputs/thielen

python preprocessing/download_raw.py --dataset cv100 --output-dir ../acra_runs/raw/castillos
python preprocessing/raw_to_npz.py --dataset cv100 --raw-root ../acra_runs/raw/castillos/4Class-CVEP --output-dir ../acra_runs/inputs/cv100
```

入口核对公开原始文件校验和、官方标签和试次标识，重建固定刺激事件延迟矩阵，并校验生成数组的 dtype、形状和 SHA-256。预处理输出需要新目录。尝试下载和转换单被试时，可在对应两条命令上加 `--subjects 1`。训练需要完整的数据集。

- Thielen2021 使用官方 V3 的 30 名被试，每人 5 个原始 GDF block，每 block 20 类各一次。按原始触发分割，连续数据使用 1–60 Hz、1,691 taps 的零相位 FIR。通道顺序为 `Fpz, T7, O1, POz, Oz, Iz, O2, T8`，512 Hz，截取每次试验起始后的 2,150 点。 [公开数据](https://doi.org/10.34973/9txv-z787)
- CastillosCVEP100 使用 12 名被试的四类 `mseq100`，每人 15 个 block，每 block 四类各一次。通道顺序为 `O1, O2, Oz, Pz, P3, P4, P8, P7`，500 Hz，每试次从原始起点截取 1,100 点，再逐试次作四阶 1–60 Hz Butterworth SOS 零相位滤波，转换为 μV。 [公开数据](https://zenodo.org/records/8255618)

已有经过相同预处理的完整数组时，可以先验证再训练。

```bash
python preprocessing/verify_inputs.py --dataset cv100 --input-dir ../acra_runs/inputs/cv100 --mode array-exact --report ../acra_runs/cv100-input-check.json
```

## 训练和评估

对每个目标被试，按被试编号将其余被试分成五个内层验证组。每组只用其他源被试拟合。源验证确定设置后，对所有源被试重新拟合。使用种子 `71, 172, 273`，分别评估每类 `k=0, 1, 2, 3` 个校准试次。每折目标 Query 固定为 Thielen block 5 或 Castillos blocks 11–15，均为 20 个试次。正校准量取该目标的前 `k` 个 block 作为 Support。EA 条件在 `k=0` 使用源参考矩阵，在 `k>0` 使用 Support 估计变换。Query 只参与打分。

先运行一个完整外层折。随后运行其余折和两种对齐设置，每折使用单独的输出目录。

```bash
python training/run_variants.py --dataset cv100 --input-dir ../acra_runs/inputs/cv100 --target 1 --alignment EA --output-dir ../acra_runs/cv100/EA/t01 --device cpu
```

```bash
for dataset in cv100 thielen; do
  targets=12
  if [ "$dataset" = thielen ]; then targets=30; fi
  for alignment in EA none; do
    for target in $(seq 1 "$targets"); do
      fold=$(printf 't%02d' "$target")
      output="../acra_runs/$dataset/$alignment/$fold"
      if [ -f "$output/result.json" ]; then continue; fi
      python training/run_variants.py --dataset "$dataset" --input-dir "../acra_runs/inputs/$dataset" \
        --target "$target" --alignment "$alignment" --output-dir "$output" --device cpu || exit 1
    done
  done
done
```

每折记录源训练／验证被试、选择结果、Support／Query 试次标识、分类分数与模型状态。汇总完整队列时，先在同一目标内平均三个种子的指标，再在被试间计算均值与样本标准差。ITR 的单位为 bit/min，使用刺激时长，准确率低于或等于随机水平时计为 0。只跑了一种对齐设置时，可在汇总命令加 `--alignment EA` 或 `--alignment none`。

```bash
python evaluation/summarize.py --dataset cv100 --run-dir ../acra_runs/cv100 --output ../acra_runs/cv100-summary.json
```

## 推理和自采 session

使用刚训练出来的状态预测对应公开目标被试，或传入自己的预处理 EEG。`--public-fold` 输入是 `raw_to_npz.py` 生成的该折目标被试文件。

```bash
python deployment/decoder.py --state ../acra_runs/cv100/EA/t01/state.pt --model ACRA-CF \
  --input ../acra_runs/inputs/cv100/s01.npz --public-fold --seed 71 --k 3 --output ../acra_runs/predictions.json
```

应用于单独的校准与测试输入时，去掉 `--public-fold`。输入 NPZ 包含 `query` 和预算对应的 `support_kN`、`labels_kN`。EEG 形状为 `[试次, 8, 时间点]`。`k=0` 仅提供 `query`。使用自己生成且来源可信的 `.pt` 状态。

运行离线自采 session 评估时，准备每个 session 的预处理 NPZ，包含 `X (60, 8, 1100)`、`y (60,)`（类标 0–3）和 `block (60,)`（编号 1–15），通道与刺激码类别顺序与公开 CVEP100 一致。每个 block 四类各一次。按公开数据同样的 500 Hz、1,100 点和 1–60 Hz SOS 方案从自采信号截取与预处理。下例使用 12 折公开模型的状态。评估器逐个留出自采 block，用其余最早的 `k` 个 block 校准，逐折和种子累计全部 60 条预测后计算指标，最后汇总各 session。对 `none` 设置运行同一命令时替换 `--state-dir`、`--alignment` 和输出名。

```bash
python deployment/evaluate_sessions.py --sessions ../acra_runs/local/session01.npz ../acra_runs/local/session02.npz \
  --state-dir ../acra_runs/cv100/EA --alignment EA --output ../acra_runs/local-EA-summary.json
```

## 复现范围

本目录包含两个 ACRA 变体从公开原始记录重新训练和评估所需的代码。自采评估需要用户提供自己的 session EEG；第三方神经网络的同协议训练依赖各自的实现和训练环境，上游版本见 [BASELINES.md](BASELINES.md)。GPU、CPU 及数值库版本可能影响新训练的浮点分数。输入数组校验只确认数据一致性。完整队列的指标以实际执行的每折结果为准。
