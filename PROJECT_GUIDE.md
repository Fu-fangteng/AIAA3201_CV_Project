# VSR 项目说明文档

**课程：** AIAA 3201 Introduction to Computer Vision, Spring 2026
**截止日期：** 2026-05-17
**任务：** 4× 视频超分辨率（Video Super-Resolution），对比 6 种方法

---

## 一、项目概述

超分辨率的目标：输入低分辨率（LR）帧（64×112），输出高分辨率（HR）帧（256×448），放大 4×。

项目分三个部分：

| 部分 | 内容 | 状态 |
|------|------|------|
| Part 1 | 手工基线：Bicubic、Lanczos、Temporal Averaging、SRCNN | ✅ 已完成 |
| Part 2 | AI 方法：Real-ESRGAN（零训练）+ BasicVSR++（微调） | 🔲 代码就绪，待 HPC |
| Part 3 | 自研方法：Conditional Flow Matching U-Net | 🔲 代码就绪，待 HPC |

---

## 二、当前进度与结果

### Part 1（已完成，100 clips，Vimeo-90K ×4）

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|--------|--------|---------|
| Bicubic | 30.24 dB | 0.8603 | 0.2958 |
| Lanczos | 30.52 dB | 0.8649 | 0.2945 |
| Temporal Avg | 26.39 dB | 0.7902 | 0.3689 |
| **SRCNN** | **31.04 dB** | **0.8761** | **0.2301** |

**关键发现：**
- Temporal Avg PSNR 最低，因为没有运动对齐，运动区域模糊
- SRCNN 感知质量（LPIPS）大幅优于插值方法

### Part 2 & 3（待 HPC 结果填入）

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|--------|--------|--------|---------|
| Real-ESRGAN | TBD | TBD | TBD |
| BasicVSR++ | TBD | TBD | TBD |
| CFM (ours) | TBD | TBD | TBD |

---

## 三、目录结构

```
vsr_project/
├── data/
│   └── vimeo_super_resolution_test/   # 测试集
│       ├── low_resolution/            # LR 帧 (64×112)
│       ├── target/                    # HR ground truth (256×448, 仅 im4)
│       ├── input/                     # 预计算 bicubic 上采样帧
│       └── sep_testlist.txt           # clip 路径列表
│
├── checkpoints/                       # 模型权重
│   └── srcnn_best.pth                 # Part 1 SRCNN（已有）
│
├── outputs/
│   ├── results.csv                    # Part 1 结果（已有）
│   └── results_all.csv                # Part 1+2+3 合并（运行后生成）
│
├── configs/
│   ├── basicvsrpp_local.yml
│   ├── basicvsrpp_hpc.yml
│   ├── flow_matching_local.yml
│   └── flow_matching_hpc.yml
│
├── src/
│   ├── data_utils.py
│   ├── metrics.py
│   ├── srcnn.py
│   ├── train_srcnn.py
│   ├── interpolation.py
│   ├── temporal_fusion.py
│   ├── realesrgan_inference.py
│   ├── basicvsrpp/
│   │   ├── arch.py
│   │   ├── inference.py
│   │   └── finetune.py
│   └── flow_matching/
│       ├── model.py
│       ├── train.py
│       └── inference.py
│
├── evaluate.py                        # Part 1 评估
├── evaluate_part2.py                  # Part 2 评估
├── evaluate_part3.py                  # Part 3 评估
├── requirements.txt                   # Part 1 依赖
└── requirements_part23.txt            # Part 2/3 依赖
```

---

## 四、文件说明

### 数据与指标

**`src/data_utils.py`**
数据加载接口。`get_clips()` 从 `sep_testlist.txt` 读 clip 列表（`offset` 参数用于划分训练/评估集），`load_lr_frames()` 加载 7 帧 LR，`load_target()` 加载 HR ground truth（仅 im4 中心帧）。

**`src/metrics.py`**
评估指标实现：
- `compute_psnr()` — Y 通道 PSNR（SR 标准评估）
- `compute_ssim()` — Y 通道结构相似度
- `compute_lpips()` — 感知距离（AlexNet），越低越好
- `compute_tlpips_sequence()` — 时序 LPIPS，衡量视频闪烁

---

### Part 1

**`src/interpolation.py`**
Bicubic 和 Lanczos 插值上采样，调用 `cv2.resize`，无需训练。

**`src/temporal_fusion.py`**
时序平均：对 7 帧对齐后取均值。因无光流对齐，运动区域模糊，PSNR 最低。

**`src/srcnn.py`**
SRCNN 模型（3 层卷积：特征提取 → 非线性映射 → 重建）。在 bicubic 上采样图像上端到端训练，学习残差细节。

**`src/train_srcnn.py`**
SRCNN 训练脚本，已在 HPC 训练完成，权重在 `checkpoints/srcnn_best.pth`。

**`evaluate.py`**
Part 1 评估：对 100 clips 跑 4 种方法，结果保存到 `outputs/results.csv`。

---

### Part 2

**`src/realesrgan_inference.py`**
Real-ESRGAN 推理封装。`build_realesrgan()` 自动下载预训练权重（`RealESRGAN_x4plus.pth`），`upscale_realesrgan()` 对单帧 LR 做 4× 超分。**不需要训练，直接用预训练模型。**

**`src/basicvsrpp/arch.py`**
BasicVSR++ 模型加载器。从 basicsr 库加载 `BasicVSRPlusPlus`（mid_channels=64，7 个 residual blocks），支持加载预训练或微调权重。若 `ckpt_path=None` 则自动从 OpenMMLab 下载预训练权重。

**`src/basicvsrpp/inference.py`**
BasicVSR++ 推理。`infer_clip()` 接收 7 帧 LR 列表，返回 7 帧 HR 预测。BasicVSR++ 用双向传播（forward + backward propagation）和可变形卷积对齐，在时序维度聚合信息，是当前 VSR 的强基线。

**`src/basicvsrpp/finetune.py`**
在 Vimeo-90K septuplet 训练集上微调 BasicVSR++。
- 损失函数：Charbonnier loss（比 L2 对离群值更鲁棒）+ 可选 LPIPS 感知损失
- 从预训练权重出发，小 LR（1e-5）微调 10 epochs
- **只在 HPC 上运行**

**`evaluate_part2.py`**
Part 2 评估入口。同时运行 Real-ESRGAN 和 BasicVSR++，对 100 clips 计算 PSNR/SSIM/LPIPS，合并 Part 1 结果保存到 `outputs/results_all.csv`。

---

### Part 3

**`src/flow_matching/model.py`**
Conditional Flow Matching U-Net（CFMUNet，~58M 参数）。

架构设计：
- **输入：** 6 通道 = `concat(x_t, c)`，`x_t` 是 t 时刻噪声图，`c` 是 bicubic 上采样的条件图
- **编码器：** 4 级下采样，每级 2 个 ResBlock
- **时间条件：** 每个 ResBlock 用 **FiLM**（Feature-wise Linear Modulation）注入时间步 t 的嵌入
- **Bottleneck：** ResBlock + **Self-Attention**（全局感受野）
- **解码器：** 4 级上采样，跳跃连接
- **输出：** 速度场 `v_θ(x_t, t, c)`，shape `(B, 3, H, W)`

**`src/flow_matching/train.py`**
CFM 训练循环。Flow Matching 的训练原理：

```
x_0 ~ N(0, I)          # 纯噪声
x_1 = HR patch         # 目标图像
x_t = (1-t)·x_0 + t·x_1   # 线性插值路径，t ~ U(0,1)
v* = x_1 - x_0         # 目标速度（常数场）
L = ||v_θ(x_t, t, c) - v*||²   # MSE 损失
```

推理时沿 ODE `dx/dt = v_θ(x_t, t, c)` 从 x_0 积分到 x_1，得到 HR 图像。

支持 AMP 混合精度（CUDA）和 Cosine LR 衰减。

**`src/flow_matching/inference.py`**
CFM 推理，两个核心函数：
- `euler_ode()` — Euler 法积分 ODE，从 t=0（纯噪声）走到 t=1（HR 图像），默认 50 步
- `cfm_upscale()` — 全图推理：用**滑窗**切 patch 分别推理，用 **Gaussian 权重**混合相邻 patch，消除边界拼接伪影

**`evaluate_part3.py`**
Part 3 评估入口。加载 CFM checkpoint，对 100 clips 做 Euler ODE 推理，计算 PSNR/SSIM/LPIPS，追加到 `outputs/results_all.csv`。

---

### 配置文件

| 文件 | 用途 | 关键参数 |
|------|------|---------|
| `configs/basicvsrpp_local.yml` | 本地语法测试 | 1 epoch，10 clips，patch=64 |
| `configs/basicvsrpp_hpc.yml` | HPC 微调 | 10 epochs，batch=8，patch=256，LPIPS=on |
| `configs/flow_matching_local.yml` | 本地快速测试 | 1 epoch，200 steps，patch=32 |
| `configs/flow_matching_hpc.yml` | HPC 完整训练 | 100 epochs，batch=32，patch=64，AMP+Cosine |

---

## 五、HPC 执行步骤

> 所有命令在 `vsr_project/` 目录下执行。

---

### Step 0：安装依赖

```bash
pip install -r requirements.txt -r requirements_part23.txt
```

---

### Step 1：下载 BasicVSR++ 预训练权重

`arch.py` 会在首次运行时自动下载，但建议手动提前下载以避免超时：

```bash
mkdir -p checkpoints
wget -O checkpoints/basicvsrpp_pretrained.pth \
  "https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth"
```

---

### Step 2：微调 BasicVSR++

```bash
python src/basicvsrpp/finetune.py --config configs/basicvsrpp_hpc.yml
```

**需要：** `data/vimeo_septuplet/`（septuplet 训练集，含 7 帧 HR 序列）

**输出：**
- `checkpoints/basicvsrpp_epoch002.pth` ... `epoch010.pth`（每 2 epoch）
- `checkpoints/basicvsrpp_finetuned.pth`（最终权重）

**预计时间：** A100 上约 2–4 小时

---

### Step 3：训练 CFM

```bash
python src/flow_matching/train.py --config configs/flow_matching_hpc.yml
```

**需要：** `data/vimeo_super_resolution_test/`（测试集的 HR target 帧即可，无需 septuplet）

**输出：**
- `checkpoints/cfm_epoch010.pth` ... `cfm_epoch100.pth`（每 10 epoch）
- `checkpoints/cfm_final.pth`（最终权重）

**预计时间：** A100 上约 4–8 小时

---

### Step 4：评估 Part 2

```bash
python evaluate_part2.py \
  --basicvsrpp_ckpt checkpoints/basicvsrpp_finetuned.pth \
  --max_clips 100
```

**可选参数：**
```bash
# 只跑 Real-ESRGAN（不需要微调权重）
python evaluate_part2.py --no_basicvsrpp --max_clips 100

# 跳过 LPIPS（速度更快）
python evaluate_part2.py --no_lpips --max_clips 100
```

**输出：** `outputs/results_all.csv`（Part 1 + Real-ESRGAN + BasicVSR++ 合并）

---

### Step 5：评估 Part 3

```bash
python evaluate_part3.py \
  --cfm_ckpt checkpoints/cfm_final.pth \
  --steps 50 \
  --max_clips 100
```

**可选参数：**
```bash
# 用中间 checkpoint（如只训了 50 epoch）
python evaluate_part3.py --cfm_ckpt checkpoints/cfm_epoch050.pth

# 减少 ODE 步数加速（质量略降）
python evaluate_part3.py --steps 20 --no_lpips
```

**输出：** `outputs/results_all.csv`（追加 CFM 行）

---

### Step 6：查看最终结果

```bash
cat outputs/results_all.csv
```

预期格式：

```
method,psnr,ssim,lpips
bicubic,30.2356,0.8603,0.2958
lanczos,30.5157,0.8649,0.2945
temporal,26.3882,0.7902,0.3689
srcnn,31.0375,0.8761,0.2301
realesrgan,...,...,...
basicvsrpp,...,...,...
cfm,...,...,...
```

---

## 六、常见问题

**Q: Step 2 找不到 `data/vimeo_septuplet/`**
A: BasicVSR++ 微调需要完整的 septuplet 数据集（含训练集 7 帧 HR）。如果 HPC 上没有，可以跳过微调，直接用预训练权重评估：
```bash
python evaluate_part2.py --basicvsrpp_ckpt checkpoints/basicvsrpp_pretrained.pth
```

**Q: CFM 训练 loss 不下降**
A: 检查数据是否加载正确（`data/vimeo_super_resolution_test/target/` 下要有 `im4.png`）。可先用本地配置做 sanity check：
```bash
python src/flow_matching/train.py --config configs/flow_matching_local.yml
```

**Q: 评估时 OOM**
A: 减小 BasicVSR++ 的 clip batch（它一次推理整个 7 帧序列，显存占用大），或对 CFM 增大 stride 减少 patch 数：
```bash
python evaluate_part3.py --stride 48 --max_clips 100
```
