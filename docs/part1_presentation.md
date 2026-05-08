# Part 1 Presentation Materials — VSR Baseline

---

## Section 1: Report（客观描述）

### Part 1 实现总览

本项目 Part 1 的目标是构建一套用于 ×4 视频超分辨率的经典基准流水线。我们实现了四种方法：经典插值（Bicubic、Lanczos）、浅层卷积神经网络（SRCNN），以及多帧时序平均（含与不含 Unsharp Mask 两个变体）。代码基于 Python，使用 PyTorch、OpenCV 和 scikit-image。评测在 Vimeo-90K 超分辨率测试集和自采集野外视频数据上分别进行。

---

#### 1. 经典插值（Classic Interpolation）

实现了两种无需训练的插值基准方法：

- **Bicubic**（`cv2.INTER_CUBIC`）：在 4×4 像素邻域上拟合双三次多项式，速度快，是 SR 领域的标准下界。
- **Lanczos**（`cv2.INTER_LANCZOS4`）：基于 sinc 函数的加窗核，作用于 8×8 邻域，在高频细节保留上略优于 Bicubic。

两种方法均逐帧独立处理，通过单次 OpenCV 调用完成上采样。

#### 2. SRCNN

实现了 Dong et al.（TPAMI 2015）提出的原始 SRCNN 架构，这是最早将端到端卷积神经网络应用于单图像超分辨率的工作。网络在 patch 级别学习从 Bicubic 上采样 LR 图像到 HR 图像的映射关系。

**网络结构：**
- Conv1：1→64 通道，9×9 卷积核 — 特征提取
- Conv2：64→32 通道，1×1 卷积核 — 非线性映射
- Conv3：32→1 通道，5×5 卷积核 — HR 重建
- 仅在 YCbCr 的 Y 通道（亮度）上运算，Cb/Cr 通道直接 Bicubic 上采样

**训练配置：**
- 数据集：Vimeo-90K SR 测试集，共取 500 个 clip（与评估集不重叠）
- 输入：`input/{clip}/im4.png`（Bicubic 预上采样的中心帧）
- 标签：`target/{clip}/im4.png`（HR 真值中心帧）
- Patch 大小：32×32，每 clip 提取 64 个 → 共 32,000 个训练 patch
- 优化器：Adam，lr=1e-4，MSE 损失，50 epochs，batch size=64
- 硬件：Apple M 系列芯片（MPS 加速）
- 最优验证损失：0.001437

#### 3. 多帧时序平均（Multi-frame Temporal Averaging）

对每个目标帧（中心帧，索引 3），取前后各 2 帧共 5 帧的 LR 序列，分别进行 Bicubic 上采样后，以类高斯权重 [1, 2, 3, 2, 1] 加权平均，中心帧权重最高。

同时实现了 **Temporal + Unsharp Mask** 变体（`temporal_unsharp`）：在加权平均后追加 Unsharp Masking（σ=1.0，strength=1.5），用于补偿平均操作带来的边缘模糊。

---

#### Wild Data 处理流水线（合作者实现）

为在真实视频上进行评估，合作者搭建了一套完整的野外视频处理流水线：

1. **视频帧提取/合成**（`src/video_processing/video_io.py`）：从 `.mp4`/`.mov` 提取帧；将处理后的帧序列重新合成视频，保留原始帧率和编解码器信息。
2. **基准方法批量处理**（`src/run_baseline_frames.py`）：对帧文件夹依次应用五种方法（bicubic、lanczos、temporal、temporal_unsharp、srcnn）。
3. **定量评估**（`src/evaluate_frame_folder.py`）：计算预测帧与参考帧之间的 PSNR、SSIM、LPIPS、FID、tLPIPS。
4. **定性可视化**（`src/make_qualitative_grid.py`）：生成多方法并排对比图，用于报告中的视觉对比展示。

---

#### 评估指标

五个指标覆盖两个评估场景：

| 指标 | 含义 | 优化方向 |
|------|------|---------|
| PSNR（Y 通道） | 像素级重建精度 | 越高越好 ↑ |
| SSIM（Y 通道） | 结构相似度 | 越高越好 ↑ |
| LPIPS（AlexNet） | 感知质量 | 越低越好 ↓ |
| FID（Inception-v3） | 分布级真实感 | 越低越好 ↓ |
| tLPIPS | 时序一致性（抗闪烁） | 越低越好 ↓ |

| Metric | Scope | Direction |  
| ------------------- | -------------------- | ---------- |
| PSNR (Y channel)      | Pixel accuracy       | Higher ↑ |
| SSIM（Y channel）      | Structural similarity           | Higher ↑ |
| LPIPS（AlexNet）    | Perceptual quality             | Lower  ↓ |
| FID（Inception-v3） | Distribution-level realism         | Lower  ↓ |
| tLPIPS              | Temporal consistency (anti-flicker) | Lower  ↓ |



---

#### Vimeo-90K 基准测试结果

- **评估集：** 100 个 clip，从偏移量 500 处开始（与训练集不重叠），×4 上采样
- **评估指标：** PSNR、SSIM、LPIPS

| 方法 | PSNR (dB) | SSIM | LPIPS↓ |
|------|-----------|------|--------|
| Bicubic | 30.24 | 0.8603 | 0.2958 |
| Lanczos | 30.52 | 0.8649 | 0.2945 |
| Temporal Avg | 26.39 | 0.7902 | 0.3689 |
| **SRCNN** | **31.04** | **0.8761** | **0.2301** |


| Method | PSNR (dB) | SSIM | LPIPS↓ |                                                            
|------|-----------|------|--------|
| Bicubic | 30.24 | 0.8603 | 0.2958 |
| Lanczos | 30.52 | 0.8649 | 0.2945 |
| Temporal Avg | 26.39 | 0.7902 | 0.3689 |
| **SRCNN** | **31.04** | **0.8761** | **0.2301** |

SRCNN 在三个指标上均取得最优结果。时序平均方法表现最差，主要原因是 Vimeo-90K 序列中存在明显帧间运动，在没有光流对齐的情况下直接平均会引入跨帧模糊——这一现象直接揭示了 Part 2 引入显式运动补偿的必要性。

---

## Section 2: Flowchart Prompt (for AI diagram generation)

```
Create a clean, top-to-bottom flowchart for a Video Super-Resolution Part 1 pipeline.
Use a professional academic style with clearly labeled boxes, arrows, and color coding.

=== SECTION A: Code Implementation ===

Start: "Input Video (.mp4 / .mov)"
  → "Frame Extraction (video_io.py)" → "LR Frame Folder"

Branch into four parallel method paths from "LR Frame Folder":

Path 1 (blue) — Bicubic:
  "LR Frame" → "cv2.INTER_CUBIC (×4)" → "HR Frame"

Path 2 (blue) — Lanczos:
  "LR Frame" → "cv2.INTER_LANCZOS4 (×4)" → "HR Frame"

Path 3 (orange) — SRCNN:
  "LR Frame" → "Bicubic Pre-upscale" → "Extract Y channel"
  → "SRCNN: Conv(9×9,64) → Conv(1×1,32) → Conv(5×5,1)"
  → "Merge YCbCr" → "HR Frame"
  [Sub-note below SRCNN: "Trained: 500 clips, 32K patches, 50 epochs, MPS"]

Path 4 (green) — Temporal Averaging:
  "LR Frames ×7 (window)" → "Bicubic Upscale Each"
  → "Weighted Average [1,2,3,2,1]" → (optional) "Unsharp Mask" → "HR Frame"

All four paths merge into: "Processed HR Frame Folder"
  → "Video Assembly (video_io.py)" → "Output Video (.mp4)"

=== SECTION B: Algorithm Application ===

Two parallel branches from "Processed HR Frame Folder":

Branch 1 (grey) — Vimeo-90K Benchmark:
  "Vimeo-90K Test Set (100 clips)"
  → "evaluate.py: PSNR / SSIM / LPIPS / FID"
  → Results table:
      Bicubic:  PSNR 30.24 dB, SSIM 0.8603, LPIPS 0.2958
      Lanczos:  PSNR 30.52 dB, SSIM 0.8649, LPIPS 0.2945
      Temporal: PSNR 26.39 dB, SSIM 0.7902, LPIPS 0.3689
      SRCNN:    PSNR 31.04 dB, SSIM 0.8761, LPIPS 0.2301

Branch 2 (purple) — Wild Data:
  "Self-recorded Video" → "Wild Data Construction Method"
  → "LR/HR Frame Pairs"
  → "evaluate_frame_folder.py: PSNR / SSIM / LPIPS / FID / tLPIPS"
  → "make_qualitative_grid.py: Visual Comparison Grids"
  → "Qualitative + Quantitative Results"

End: "Part 1 Baseline Complete"

Color coding: blue=interpolation, orange=SRCNN, green=temporal, grey=vimeo eval, purple=wild data
```

---

## Section 3: Presentation Script (English, ~6 minutes)

---

### Opening (~30 seconds)

Good morning everyone. Today I'll present our Part 1 progress on the Video Super-Resolution project. The goal of Part 1 is to build and evaluate a classical baseline pipeline for ×4 video upscaling — covering traditional image processing methods and an early deep learning model — and to understand the fundamental trade-offs between computational cost and reconstruction quality.

The presentation is in two parts: first our code implementation, then how we applied these methods on real data and what results we obtained.

---

### Part 1: Code Implementation (~2.5 minutes)

#### 1.1 Classic Interpolation

We start with the two simplest baselines: **Bicubic** and **Lanczos** interpolation.

Bicubic fits a smooth cubic polynomial over a 4×4 pixel neighborhood to estimate output pixel values at the upscaled resolution. Lanczos uses a sinc-based windowed kernel over a larger 8×8 neighborhood, which in theory preserves more high-frequency texture. Both require no training — given a low-resolution frame, a single OpenCV call produces the high-resolution output. These are our absolute lower bounds in both speed and quality.

#### 1.2 SRCNN

The second method is **SRCNN** — Super-Resolution Convolutional Neural Network, proposed by Dong et al. in 2015. It is the first end-to-end deep learning approach for single-image super-resolution, and the conceptual starting point for all modern SR models.

The architecture has just three convolutional layers. The first uses a 9×9 kernel to extract patch features from the bicubic-upscaled input. The second uses a 1×1 kernel for non-linear feature mapping. The third uses a 5×5 kernel to reconstruct the final output. To keep cost low, SRCNN operates on the Y channel of YCbCr — the luminance channel that carries the most visible detail — while Cb and Cr chrominance channels are passed through bicubic upscaling unchanged.

For training, we use 500 clips from the Vimeo-90K dataset, extracting 64 random 32×32 patches per clip for a total of 32,000 training patches. We train for 50 epochs using the Adam optimizer with MSE loss, running on Apple MPS acceleration. The model converges steadily, reaching a best validation loss of 0.001437.

#### 1.3 Multi-frame Temporal Averaging

The third method exploits temporal redundancy across video frames. For each target frame, we take a 5-frame window — two frames on each side — upscale all of them with bicubic interpolation, and combine them using a Gaussian-like weighted average with weights [1, 2, 3, 2, 1], giving the center frame the highest weight.

We also implement a **Temporal + Unsharp Mask** variant: after the weighted average, we apply an unsharp mask to recover edge sharpness that is inevitably lost by averaging. This is a simple but effective post-processing step.

These two temporal methods serve as our temporal baseline before we introduce proper motion-compensated approaches in Part 2.

---

### Part 2: Algorithm Application (~2.5 minutes)

#### 2.1 Vimeo-90K Benchmark Results

We evaluate all methods on 100 clips from the Vimeo-90K test set, using a non-overlapping split from the training data. We report three metrics: PSNR and SSIM on the Y channel, and LPIPS — a perceptual distance metric based on deep features — where lower is better.

Here are our results:

- **Bicubic**: PSNR 30.24 dB, SSIM 0.8603, LPIPS 0.2958
- **Lanczos**: PSNR 30.52 dB, SSIM 0.8649, LPIPS 0.2945
- **Temporal Averaging**: PSNR 26.39 dB, SSIM 0.7902, LPIPS 0.3689
- **SRCNN**: PSNR 31.04 dB, SSIM 0.8761, LPIPS 0.2301

A few observations. First, SRCNN outperforms all classical methods on every metric, including LPIPS — confirming that even a very shallow CNN with only three layers can learn perceptually meaningful improvements over hand-crafted interpolation.

Second, Temporal Averaging is the weakest method, sitting nearly 4 dB below bicubic on PSNR. This is because the Vimeo-90K sequences contain significant motion between frames, and without optical flow alignment, averaging across misaligned frames introduces inter-frame blur. This directly motivates Part 2: proper multi-frame fusion requires explicit motion compensation, which is what BasicVSR and similar methods address.

In addition to PSNR, SSIM, and LPIPS, we have also integrated **FID** — Fréchet Inception Distance — and **tLPIPS** — Temporal LPIPS — into our evaluation framework. tLPIPS specifically measures flickering by comparing the perceptual difference between consecutive predicted frames against the same difference in the reference sequence. These metrics will be central to our Part 2 and Part 3 evaluation.

#### 2.2 Wild Data Results

The second part of our evaluation targets real-world footage. My partner built a complete wild video processing pipeline. Starting from self-recorded videos, a **Wild Data Construction Method** is applied to generate paired low-resolution and high-resolution references. The pipeline uses dedicated tools for frame extraction, per-frame method execution, and reassembling results back into video.

We then evaluate all Part 1 methods on this self-collected data, reporting PSNR, SSIM, LPIPS, FID, and tLPIPS. We also generate side-by-side visual comparison grids — patch-level zoom-ins that make the quality difference between methods immediately visible. SRCNN consistently recovers fine-grained texture that is completely lost by bicubic upscaling, and this is most clearly seen in the qualitative comparisons.

---

### Closing (~30 seconds)

To summarize Part 1: we have implemented and evaluated four upscaling methods — Bicubic, Lanczos, SRCNN, and Temporal Averaging — on both the Vimeo-90K benchmark and real-world collected data. We have built a complete evaluation framework covering five metrics including temporal consistency. SRCNN achieves the best results, while Temporal Averaging highlights the fundamental limitation of frame averaging without motion alignment.

These results form our Part 1 baseline, and they set the quantitative foundation for Part 2, where we move to BasicVSR and Real-ESRGAN.

Thank you.

---
