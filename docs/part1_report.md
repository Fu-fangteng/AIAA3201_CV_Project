
# Progress Report: Video Super-Resolution

## 1. Project Overview

This project studies **4× video super-resolution (VSR)**, with the goal of reconstructing high-resolution video frames from low-resolution inputs while preserving both **spatial detail** and **temporal consistency**. Our work follows a staged roadmap. We have already completed **Part 1**, which focuses on classical and lightweight learning-based baselines, and we are now preparing for **Part 2** and **Part 3**, where the pipeline will be extended toward modern recurrent VSR and generative enhancement.

At this stage, our implementation is built in **Python**, with **PyTorch**, **OpenCV**, and **scikit-image** as the main dependencies. We evaluate the methods on both the **Vimeo-90K super-resolution benchmark** and a **self-collected wild video setting** to study not only controlled benchmark performance but also practical behavior on real video data.

---

## 2. Current Progress Summary

So far, we have completed the full implementation and evaluation of the **Part 1 baseline pipeline**. This includes:

- two classical interpolation methods: **Bicubic** and **Lanczos**
- one shallow CNN baseline: **SRCNN**
- one multi-frame temporal averaging baseline, with and without **Unsharp Mask**

We also established a usable evaluation and visualization workflow for real-world videos, including frame extraction, batch inference, metric computation, and qualitative comparison grids. Quantitatively, **SRCNN currently performs best on the benchmark setting**, while the temporal averaging baseline reveals a clear limitation of naive temporal fusion under motion.

In other words, our current results already justify the need for **explicit alignment and temporal modeling**, which naturally motivates the next stage of the project.

---

## 3. Completed Work: Part 1 Baseline Pipeline

### 3.1 Classical Interpolation

We implemented two training-free interpolation baselines as lower-bound references for the SR task.

#### Bicubic
Bicubic interpolation was implemented with `cv2.INTER_CUBIC`. It fits a cubic function over a local neighborhood and is widely used as a standard baseline in super-resolution. Its main advantage is efficiency and stability.

#### Lanczos
Lanczos interpolation was implemented with `cv2.INTER_LANCZOS4`. Because it is based on a windowed sinc kernel, it tends to preserve high-frequency details slightly better than Bicubic, although the gain is usually modest.

Both methods are applied **frame by frame**, with no temporal modeling.

---

### 3.2 SRCNN

We implemented the original **SRCNN** architecture proposed by Dong et al., one of the earliest end-to-end CNN models for image super-resolution. The model learns a mapping from a **Bicubic-upsampled LR image** to the corresponding HR target.

#### Network architecture
- **Conv1:** 1 → 64 channels, kernel size 9×9  
- **Conv2:** 64 → 32 channels, kernel size 1×1  
- **Conv3:** 32 → 1 channel, kernel size 5×5  

Following the original design, the network operates only on the **Y channel in YCbCr space**, while the Cb and Cr channels are upsampled with Bicubic interpolation and merged back afterward.

#### Training setup
- **Dataset:** Vimeo-90K SR benchmark, using 500 clips for training
- **Input:** `input/{clip}/im4.png`
- **Target:** `target/{clip}/im4.png`
- **Patch size:** 32×32
- **Patch sampling:** 64 patches per clip, for a total of 32,000 training patches
- **Optimizer:** Adam
- **Learning rate:** 1e-4
- **Loss:** MSE
- **Epochs:** 50
- **Batch size:** 64
- **Hardware:** Apple Silicon with MPS acceleration

The best validation loss reached **0.001437**, indicating that the model converged stably under the current setup.

---

### 3.3 Multi-frame Temporal Averaging

To explore a minimal temporal baseline, we implemented a **five-frame weighted temporal averaging** scheme. For each target frame, we take two preceding and two following frames, upsample them individually with Bicubic interpolation, and then fuse them using Gaussian-like weights:

`[1, 2, 3, 2, 1]`

The center frame receives the largest weight, while neighboring frames contribute supporting information.

We also implemented a variant called **Temporal + Unsharp Mask**, where an Unsharp Mask is applied after averaging to partially restore edge sharpness lost during fusion.

Although simple, this baseline is useful because it isolates a key question: **can temporal information help if we do not explicitly align motion?** Our current answer is largely no, especially when inter-frame motion is non-negligible.

---

## 4. Wild Video Processing Pipeline

To evaluate the methods beyond benchmark clips, our collaborator implemented a complete **wild video processing pipeline** for real-world testing.

This pipeline includes:

1. **Frame extraction and video reconstruction**  
   Raw `.mp4` and `.mov` videos are converted to frame sequences, and processed results are reassembled into output videos while preserving frame rate and codec settings.

2. **Batch baseline inference**  
   A unified script runs all implemented baseline methods over frame folders, including Bicubic, Lanczos, Temporal Average, Temporal + Unsharp, and SRCNN.

3. **Quantitative evaluation**  
   Metrics such as PSNR, SSIM, LPIPS, FID, and tLPIPS are computed between restored frames and reference frames where available.

4. **Qualitative visualization**  
   Multi-method comparison grids are generated to facilitate visual analysis in the final report and slides.

This part of the work is especially useful because it pushes the project closer to a practical VSR workflow rather than a benchmark-only exercise.

---

## 5. Evaluation Metrics

We currently use five metrics to cover pixel fidelity, perceptual quality, and temporal consistency.

| Metric           | What it measures                            | Direction          |
| ---------------- | ------------------------------------------- | ------------------ |
| PSNR (Y channel) | pixel-level reconstruction fidelity         | Higher is better ↑ |
| SSIM (Y channel) | structural similarity                       | Higher is better ↑ |
| LPIPS            | perceptual similarity                       | Lower is better ↓  |
| FID              | distribution-level realism                  | Lower is better ↓  |
| tLPIPS           | temporal consistency / anti-flicker quality | Lower is better ↓  |

This metric set gives us a more balanced view than PSNR or SSIM alone. In particular, LPIPS, FID, and tLPIPS are important because visually pleasing VSR does not always correlate with the highest pixel-wise score.

---

## 6. Benchmark Results on Vimeo-90K

We evaluated the current Part 1 methods on **100 Vimeo-90K clips**, starting from offset 500 to avoid overlap with the training subset. The scale factor is **×4**.

| Method       | PSNR (dB) |       SSIM |    LPIPS ↓ |
| ------------ | --------: | ---------: | ---------: |
| Bicubic      |     30.24 |     0.8603 |     0.2958 |
| Lanczos      |     30.52 |     0.8649 |     0.2945 |
| Temporal Avg |     26.39 |     0.7902 |     0.3689 |
| **SRCNN**    | **31.04** | **0.8761** | **0.2301** |

### Key observations

First, **SRCNN achieves the best performance across all three reported benchmark metrics**, which confirms that even a shallow learned mapping is already more effective than pure interpolation for this task.

Second, **Lanczos is slightly stronger than Bicubic**, which is consistent with its better high-frequency preservation, but the gain remains relatively limited.

Third, and most importantly, **temporal averaging performs significantly worse than all other methods**. This is not surprising in hindsight: Vimeo-90K sequences contain noticeable motion, so averaging neighboring frames without alignment introduces cross-frame blur instead of useful temporal fusion.

This negative result is actually informative. It strongly suggests that temporal information is only helpful when the pipeline can first **estimate motion and align features properly**. That finding directly motivates the design of Part 2.

---

## 7. Lessons Learned from Part 1

Part 1 has already given us several concrete insights.

A purely frame-wise baseline is simple and stable, but it cannot recover genuinely missing details from neighboring frames. SRCNN improves local reconstruction quality, yet it still operates on a single image and therefore ignores temporal redundancy. On the other hand, naive temporal fusion fails in moving scenes because neighboring content is not spatially aligned before averaging.

Taken together, these findings make the next step quite clear: if we want video super-resolution to benefit from multiple frames, we need a method that performs **explicit motion estimation, alignment, and long-range feature propagation**. This is exactly the role of recurrent VSR models such as BasicVSR.

---

## 8. Next Step: Part 2

For **Part 2**, we plan to reproduce a modern VSR pipeline based on **BasicVSR**. Instead of enhancing each frame independently, we will feed a sequence of consecutive LR frames into the model and use **optical flow** for motion estimation and alignment. After that, **bidirectional propagation** will aggregate information from both past and future frames before a reconstruction module produces the final HR output.

On top of this backbone, we may further add **Real-ESRGAN** as a perceptual enhancement module. The motivation here is straightforward: even strong reconstruction models can still produce over-smoothed outputs, while GAN-based enhancement may generate sharper and more realistic textures.

Our expectation is that Part 2 will substantially improve temporal consistency and visual quality over Part 1, even if some GAN-based variants do not necessarily maximize PSNR.

---

## 9. Exploration Plan: Part 3

In **Part 3**, we plan to explore two more advanced directions that move beyond straightforward VSR reproduction.

### Direction A: Flow Matching for Efficient Generative VSR

The first direction is to study **Flow Matching** as a more efficient generative extension for super-resolution. Instead of treating restoration as a long sequence of discrete diffusion denoising steps, we aim to model it as a **continuous conditional flow** from a simple latent distribution toward the HR target.

Concretely, the LR frame or video feature representation will be used as conditioning input, and the model will learn a vector field that gradually transports the sample toward a realistic HR result. At inference time, this trajectory can be solved with a relatively small number of ODE steps.

The main appeal of this direction is the possibility of recovering realistic details with **lower inference cost** than diffusion-style generation. Since VSR must be applied repeatedly across many frames, this efficiency advantage could be especially meaningful.

### Direction B: Stable Diffusion + ControlNet-Tile

The second direction is to use **Stable Diffusion with ControlNet-Tile** as a perceptual enhancement module. Our plan is not to generate frames from scratch. Instead, we will first produce a **coarse but structurally reliable SR result**, for example from BasicVSR, and then use diffusion-based refinement to improve texture quality.

In this setup, **ControlNet-Tile** will be introduced during the refinement stage to preserve layout, edges, and local structure while allowing the diffusion model to add richer high-frequency details. This makes it a more controlled enhancement process rather than unconstrained image generation.

A major challenge here is **temporal flickering**. If each frame is enhanced independently, the synthesized textures may vary from frame to frame and become visually unstable. To mitigate this issue, we plan to explore lightweight temporal consistency strategies such as **LoRA-style adaptation across frames**.

---

## 10. Remaining Challenges

Although our progress so far is solid, several challenges remain.

- **Temporal modeling is still incomplete.**  
  Part 1 clearly exposes the weakness of naive temporal fusion, but the recurrent alignment-based solution has not yet been integrated.

- **Perceptual quality and fidelity remain in tension.**  
  Methods that maximize PSNR are not always the ones that look the most realistic, especially for fine textures.

- **Generative enhancement may introduce instability.**  
  Both Flow Matching and diffusion-based refinement may improve realism, but they also raise the risk of hallucinated details or flickering across frames.

These are not just engineering issues; they are also central research trade-offs in modern super-resolution.

---

## 11. Conclusion

Overall, our project has made meaningful progress. We have completed a reasonably comprehensive **Part 1 baseline suite**, including interpolation methods, SRCNN, and simple temporal fusion. We also established a usable training, evaluation, and visualization pipeline on both benchmark and real-world video data.

The current results are already informative: **SRCNN is the strongest baseline so far**, while naive temporal averaging fails under motion, highlighting the necessity of explicit alignment. This gives us a strong empirical foundation for moving into **Part 2 with BasicVSR**, and later into **Part 3 with Flow Matching and diffusion-based enhancement**.

At this point, the project has moved beyond simple implementation. We now have both a working baseline system and a clear technical direction for the next stages, with concrete questions about alignment, realism, efficiency, and temporal consistency guiding the remaining work.