# Noise-Aware Multimodal Emotion Recognition

本项目旨在研究噪声条件下的语音–生理多模态情感识别。模型的长期目标是联合利用带噪
语音 waveform 与 ECG、BVP、EDA、TEMP 等外周生理时序，预测 arousal 和 valence。

语音和生理是两个平等的情感模态：生理不是语音的单向补偿。完整 V1/V2 使用学习式动态
融合；V3.3 小数据模型使用 arousal/valence 独立的有界动态门控，并严格服从模态
availability。本项目不是语音增强系统，不预测干净语音、不输出去噪波形，也不进行
source separation。

## 当前状态

当前已经实现公共数据契约、标签协议、生理与 WavLM 语音分支、质量感知动态融合、
arousal/valence 分类、损失、checkpoint、参与者独立评估，以及 K-EmoCon 数据适配和
服务器训练入口。

K-EmoCon V1 使用参与者级 `pre_audio/P*.wav`、self annotations，以及 BVP、EDA、TEMP。
数据以 5 秒非重叠窗口读取。切分以完整 debate dyad 为单位，确保同一会话的两位参与者
不会跨越 train/validation/test。Polar_HR 是心率而非原始 ECG；默认配置不把它声明成
ECG，也不使用误放在 `annotations/` 下的 CASE 标签。

## Python 环境

要求 Python 3.11 或更高版本。建议在当前项目目录创建并激活独立虚拟环境，然后执行
editable install：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

以上命令不需要激活虚拟环境，并确保依赖只安装到当前项目的 `.venv`。如果本机使用其他
受支持的 Python 版本，请相应调整第一条命令。不要在未经确认的全局环境中安装项目依赖。

## 检查命令

完成 editable install 后，可运行：

```powershell
.\.venv\Scripts\python.exe -c "import emotion_model; print(emotion_model.__version__)"
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m mypy src
```

测试必须离线执行；后续 WavLM 单元测试只允许使用本地创建的 tiny 配置，不下载预训练
权重。

## K-EmoCon 服务器运行

所有配置路径都相对于项目根目录。训练和评估入口现在默认使用
`configs/kemocon_v2.yaml`：

```text
data_root: data/K-EmoCon
manifest: artifacts/kemocon/manifest_self.json
wavlm_model: models/wavlm-base
output_dir: runs/kemocon_v2
```

先显式缓存 WavLM 权重；训练和测试过程随后只读取本地目录：

```bash
python scripts/cache_wavlm.py
python scripts/prepare_kemocon.py
python scripts/validate_kemocon.py --workers 8
python scripts/train_kemocon.py --fold 0
```

V2 针对冻结 WavLM 和 24 GB RTX 4090 使用 `batch_size: 32`、16 个 DataLoader
worker、`5e-5` 学习率和 `0.3` dropout。训练期只对“语音和生理都存在”的样本按
`0.2` 概率隐藏生理模态，绝不会把一个样本的两个模态同时丢掉。这里没有向语音波形注入
噪声，也没有语音增强或波形重建。

每个 epoch 的训练与验证均显示 batch 进度条；epoch 结束后控制台保留训练/验证损失、
arousal/valence validation macro-F1、checkpoint 选优值、学习率、耗时和 CUDA 峰值
显存。V2 使用两项 validation macro-F1 的均值保存 `best.pt`，并通过
`ReduceLROnPlateau` 调低学习率；连续 6 轮选优值不提升时早停。

训练结束会自动加载 `best.pt` 评估测试集，并在原本两个模态都有效的相同测试窗口上运行
`full`、`speech_only`、`physiology_only` 三种受控消融。如果需要重新评估已有 V2
模型，可运行：

```bash
python scripts/evaluate_kemocon.py --fold 0
```

### V3.3 小数据任务自适应模型

`configs/kemocon_v3_lightweight.yaml` 是小数据场景的推荐低容量基线。它冻结 WavLM，
一次前向同时读取固定的 H9–H12 情感层平均和 H1–H2 连续声学/噪声条件平均；后者只通过
零初始化、有界的 FiLM 调制 128 维语音 embedding。生理侧使用逐通道独立的两层 tiny
Conv1D。融合先把两种模态投影到共同空间，再为 arousal 和 valence 分别学习有界 gate
score；这些权重不是经过校准的真实可靠性。缺失模态权重严格为 0，唯一可用模态严格为
1。

```bash
python scripts/train_kemocon.py \
  --config configs/kemocon_v3_lightweight.yaml \
  --fold 0

python scripts/evaluate_kemocon.py \
  --config configs/kemocon_v3_lightweight.yaml \
  --fold 0
```

三个 K-EmoCon 入口会把当前项目的 `src` 放到模块搜索首位，避免服务器上其他旧副本的
`emotion_model` 抢先被导入；因此从项目根目录执行时不需要额外设置 `PYTHONPATH`。

V3.3 不进行语音增强、去噪或重建，也不预测噪声类别、SNR 或真实可靠性；连续条件仅
用于 bounded embedding modulation。speech/physiology 辅助分类损失各为 0.1，训练
使用参与者均衡采样和对称模态 dropout，checkpoint 按验证集 equal-participant 的
arousal/valence macro-F1 均值选择。每个 epoch 仅在验证集分别搜索两项任务的 high-class
概率阈值（固定 0.05–0.95 网格、步长 0.01），并将最佳阈值写入 checkpoint；测试只读取
并应用已保存阈值，禁止重新拟合。训练同时记录平均融合权重和预测低类比例，以便发现门控
或类别塌缩。类别权重使用 `class_weight_power: 0.5` 的平方根逆频率，降低少数类过度
预测；V1/V2 缺省为 `1.0` 且关闭阈值校准，保持原行为。旧配置省略 `model.variant` 时
继续构建 `full_noise_aware`。

V3 使用 dyad-safe 的单次固定比例划分，配置目标为训练/验证/测试
`0.70/0.15/0.15`。同一对话的两位参与者始终进入同一集合；当前 16 个完整 session
无法精确表示该比例，因此会先确定最接近的正整数 session 数，再以不读取标签的方式
联合平衡窗口数和已声明模态模式，并确保可行时验证/测试都有缺失模态覆盖。V3.3 使用
新的 `split.seed: 2026`，避免继续针对已经查看过的旧测试参与者调参。V3.3 只接受
`--fold 0`，默认关闭测试集模态消融；V1/V2 继续保留原行为。

如果 24 GB 显存不足，把 V2 配置中的 batch size 先降为 16，再降为 8；这主要降低峰值
显存，不保证直接提高准确率。worker 数应根据服务器 CPU 和共享内存情况调整。

V1/V2 完成全部 5 折：

```bash
python scripts/train_kemocon.py --fold 0
python scripts/train_kemocon.py --fold 1
python scripts/train_kemocon.py --fold 2
python scripts/train_kemocon.py --fold 3
python scripts/train_kemocon.py --fold 4
```

断点恢复也只接受项目内相对路径：

```bash
python scripts/train_kemocon.py \
  --fold 0 \
  --resume runs/kemocon_v2/fold_0/best.pt
```

项目不再生成 `last.pt`。断点恢复会从当前最佳验证 checkpoint 继续。每折保存：

- `run_config.yaml`：应用命令行 fold 覆盖后的有效相对路径配置；
- `environment.json`：Python、PyTorch、Transformers、CUDA 和 GPU 信息；
- `split_summary.json`：参与者、会话、记录、模态可用性、参数量和类别权重；
- `normalizer.json`：仅由该折训练参与者拟合的通道统计；
- `train.log`：简洁、带时间戳的关键运行日志；
- `history.jsonl`：逐 epoch 损失、验证指标、选优值、调度前后学习率、实际模态
  dropout 比例、耗时和显存；
- `best.pt`：按配置的 validation selection metric 选择的 checkpoint；
- `training_summary.json`：停止原因、最佳轮次、运行状态和关键测试指标；
- `test_metrics.json`：完整测试集的窗口、参与者、模态分层和 confusion matrix；
- `test_ablation_metrics.json`：仅在配置启用时保存受控模态消融。

旧实验仍由 `configs/kemocon_v1.yaml` 完整保留；复现旧结果时必须显式指定，例如：

```bash
python scripts/train_kemocon.py --config configs/kemocon_v1.yaml --fold 0
python scripts/evaluate_kemocon.py --config configs/kemocon_v1.yaml --fold 0
```

当前 K-EmoCon 阶段没有实现 EEG、IBI、不规则采样建模、独立 quadrant 头、语音增强、
source separation 或说话人分离。
