计算机视觉课程实验报告：图像到图像生成实验（Cityscapes）

课程名称：计算机视觉

实验题目：基于 Pix2Pix [1] 的城市街景图像生成

学生姓名：程逸雷 曹相阳

学号：1120231315 1120233161

提交日期：2025年12月27日

代码仓库：[sukurajima-mai/cv_hw2](https://github.com/sukurajima-mai/cv_hw2)

https://github.com/sukurajima-mai/cv_hw2

---

# 一、 实验背景与目标

### 1.1 实验背景

图像到图像转换（Image-to-Image Translation）旨在学习从一种视觉域到另一种视觉域的映射关系。本实验以 Cityscapes [2] 数据集为基础，使用 Pix2Pix (Conditional GAN) 模型，实现从语义分割掩膜（Semantic Label）到真实街景照片（Photo）的生成任务。

### 1.2 实验目标

1. 理解 Conditional GAN (Pix2Pix) 的对抗训练机制与生成原理。
2. 实现从语义标签图到真实街景照片的高质量生成。
3. 探究 L1 Loss 与 GAN Loss 对生成结构和细节的影响。
4. 使用 PSNR, SSIM, MAE, FID 等指标对生成结果进行定量评估。

---

# 二、 实验环境与模型配置

### 2.1 硬件与软件环境

* 操作系统：Windows / Git Bash 环境
* Python版本：Python 3.8 (Anaconda环境)
* 深度学习框架：PyTorch 1.12+ / CUDA 11.8
* 关键依赖库：dominate, visdom, scikit-image, matplotlib, wandb

### 2.2 数据集准备

* 数据来源：Cityscapes 数据集。
* 数据格式：拼接图像（左侧 Photo，右侧 Label）。
* 预处理：训练时采用 BtoA 模式（即 Input=Label, Target=Photo），图像分辨率调整为 256x256。

### 2.3 模型架构与参数设置

代码主要参考了开源项目 `pytorch-CycleGAN-and-pix2pix`  **[6]** 。在此基础上，针对 Cityscapes 数据集进行了数据预处理接口的适配，并调整了部分超参数以适应本地显存环境。本实验采用 Pix2Pix 模型架构：

* 生成器 (Generator)：U-Net 256 结构（通过跳跃连接保留低层结构信息）。
* 判别器 (Discriminator)：PatchGAN（关注局部纹理细节）。
* 损失函数：

  $$
  L = L_{cGAN}(G, D) + \lambda L_{L1}(G)
  $$

  其中 $\lambda$ 设置为 100，以平衡生成的真实感与结构一致性。
* 优化器：Adam (lr=0.0002, beta1=0.5)。
* 训练参数：
* Epochs: 200
* Batch Size: 1
* Direction: BtoA

---

# 三、 训练过程与结果展示

### 3.1 训练损失曲线 (Loss Curves)

![](./pytorch-CycleGAN-and-pix2pix/training_curve.png)

分析：

* G_L1 损失：随着训练进行逐渐下降，表明模型在像素级重建任务上收敛良好，成功学习到了从语义标签到真实街景的映射关系。
* G_GAN 损失：在一定范围内缓慢上升且震荡，证明生成器在不断适应判别器的判别能力，从而生成了更具逼真纹理细节的图像。
* D_real & D_fake损失: 两条线都从高位震荡下行，最后收敛在 0.1 - 0.3 的低位区间。说明判别器与生成器形成了有效的对抗博弈。

### 3.2 生成结果可视化 (Qualitative Results)

| 输入语义标签 (Input Label)                                                                     | 生成街景 (Generated)                                                                           | 真实街景 (Ground Truth)                                                                        |
| ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\109_real_A.png) | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\109_fake_B.png) | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\109_real_B.png) |
| ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\115_real_A.png) | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\115_fake_B.png) | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\115_real_B.png) |
| ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\97_real_A.png)  | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\97_fake_B.png)  | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\97_real_B.png)  |
| ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\10_real_A.png)  | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\10_fake_B.png)  | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\10_real_B.png)  |

主观评价：生成的图像在天空、道路、数目等大块场景表现良好，但是道路细节诸如箭头、车道线，建筑行人细节等仍需要细化。

---

# 四、 定量评估与对比实验

### 4.1 评估指标说明

* PSNR (峰值信噪比)：衡量像素误差，数值越高越好。
* SSIM (结构相似性)：衡量结构一致性，数值越接近 1 越好。
* MAE (平均绝对误差)：数值越低越好。
* FID (Frechet Inception Distance)：衡量生成分布与真实分布的距离，数值越低越真实。

### 4.2 评估指标展示及分析

|              | base(L1+cGAN)                                                                                  | L1 alone                                  |
| :----------: | ---------------------------------------------------------------------------------------------- | ----------------------------------------- |
| 处理图片数量 | 500                                                                                            | 30                                        |
|     MAE     | 0.1217                                                                                         | 0.0943                                    |
|     PSNR     | 15.7932                                                                                        | 17.6657                                   |
|     SSIM     | 0.3998                                                                                         | 0.5531                                    |
|     FID     | 85.0843                                                                                        | 309.6156                                  |
|   图片示例   | ![img](pytorch-CycleGAN-and-pix2pix\results\cityscapes_pix2pix\val_latest\images\115_fake_B.png) | ![img](pytorch-CycleGAN-and-pix2pix\L1.png) |

定量评估结果显示，模型的 PSNR 为 15.79，SSIM 为 0.40, FID为85.0。虽然数值未达到传统图像复原任务（如去噪）的高标准，但这符合 cGAN 的生成特性。虽然仅L1loss获得了更高的分数，但是显然直观上其生成的图片非常模糊。

原因分析如下：

1. **多模态不确定性** ：Cityscapes 数据集的标签到照片映射具有固有的多义性（Multimodality）。例如，模型成功在指定位置生成了‘车辆’和‘树木’，其纹理和光影十分逼真（见定性分析图）。但由于生成的物体颜色、纹理细节与 Ground Truth 不完全一致（例如生成的车是深色，真值是浅色），导致基于像素误差的 PSNR 和 SSIM 指标受到惩罚。
2. **L1 vs GAN Loss 的权衡** ：较高的 L1 权重虽然能提高 PSNR，但会导致图像模糊；本实验为了追求视觉上的锐利度和真实感（由 GAN Loss 驱动），牺牲了一定的像素级对齐指标，从而获得了更好的感知质量（Perceptual Quality）。

### 4.3 创新尝试与模型探索（失败案例分析）

**为了进一步探索图像生成的边界，并在作业要求的指导下尝试最新的生成式方法**，本实验在标准的 Pix2Pix 模型之外，还尝试引入了 **Perceptual Loss (VGG Loss)[3]** 以及基于 **Diffusion Model[5]** 的生成方案。虽然受限于算力和调试时间，这些尝试未能输出优于 Baseline 的结果，但其失败现象具有重要的分析价值。

**1. 引入感知损失 (Perceptual Loss/VGG Loss) 的尝试**

* **实验设置** ：在 Pix2Pix 训练中，在 **$L_{L1}$** 基础上增加 **$\lambda_{feat} L_{VGG}$**，利用预训练 VGG19 网络计算特征空间的距离损失。
* 实验结果与可视化：
  如图 4-4 所示，引入 VGG Loss 后，生成质量反而下降，出现了明显的结构破碎和纹理伪影。
  * **视觉分析** ：生成的图像整体灰暗且布满噪点，物体边缘变得模糊且不规则（Artifacts）。相比于仅使用 L1+GAN 的基准模型，该模型未能生成清晰的车辆和建筑轮廓，画面显得“脏”且混乱。
  * **原因分析** ：VGG Loss 旨在拉近生成图与真实图在深层特征网络中的距离。然而，在权重调节不当或缺乏足够的总变分正则化（Total Variation Regularization）时，模型会过度关注高频特征的激活，从而在图像中引入大量高频噪声和伪影。此外，特征空间的优化可能在一定程度上干扰了对抗损失（GAN Loss）对整体结构的判别，导致最终成像效果不佳。

**2. 基于 ControlNet-Segmentation 的推理尝试**

* **实验设置** ：
* **基础模型** ：Stable Diffusion v1.5
* **控制网络** ：`sd-controlnet-seg` (预训练语义分割控制模型)
* **参数配置** ：Prompt 设置为 "realistic street view", Inference Steps=50, Guidance Scale=7.5。
* **输入数据** ：Cityscapes 验证集的语义标签图。
* 实验结果与可视化：
  如图 4-3 所示，尽管引入了 ControlNet[4]，生成结果依然呈现出极度异常的色彩理解偏差和结构错乱。
  * **视觉分析** ：生成的图像充满了非自然的荧光色（如高饱和度的绿、蓝、紫），且伴随严重的伪影。模型未能正确还原街景的几何结构，仿佛将语义分割图视为了一种“光影特效”进行渲染。
* 原因分析（重点）：
  这是典型的语义协议不匹配 (Semantic Protocol Mismatch) 问题。
  * **训练域差异** ：开源的 `sd-controlnet-seg` 模型通常基于 **ADE20K** 或 **COCO-Stuff** 数据集的色彩规范进行训练（例如在 ADE20K 中道路可能对应灰色，而在 Cityscapes 中道路对应紫色）。
  * **编码冲突** ：当我们将 Cityscapes 格式的标签图输入模型时，ControlNet 无法正确解码颜色对应的语义类别（例如将紫色的路面误读为异常物体）。这导致 ControlNet 向生成器发送了错误的引导信号，最终生成了语义崩坏的图像。
  * **结论** ：这证明了即便是强大的 ControlNet，在面对特定领域的专用数据集（如 Cityscapes）时，也必须进行**重新训练 (Re-training)** 或 **微调 (Fine-tuning)** 才能对齐语义空间。直接调用预训练模型是不可行的。

**3. 实验小结**

* 通过上述对比实验发现，虽然 Diffusion 和高级 Loss 在理论上上限更高，但在小样本、有限算力及快速验证的实验场景下，Pix2Pix (cGAN + L1) 依然是性价比最高、鲁棒性最强的解决方案。它在保证结构准确性的同时，以较低的计算成本实现了较好的真实感。

---

# 五、 实验总结与心得

### 5.1 实验结论

本实验基于 Pix2Pix 模型成功实现了 Cityscapes 数据集从语义标签到真实街景的图像翻译任务。通过对比实验，得出以下核心结论：

1. **对抗损失的关键性** ：仅依赖 L1 Loss 虽然能获得较高的 PSNR 数值，但生成结果模糊且缺乏纹理；引入 GAN Loss 后，虽然客观指标（PSNR）略有下降，但图像的感知质量（Perceptual Quality）显著提升，证明了判别器在恢复高频细节（如树叶纹理、路面颗粒感）上的不可替代性。
2. **通用模型 vs. 专用模型** ：在尝试引入预训练 ControlNet (Stable Diffusion) 时遭遇的“语义协议不匹配”失败表明， **通用大模型的零样本推理能力存在边界** 。在缺乏针对性微调（Fine-tuning）的情况下，专用的小参数量模型（如本实验训练的 Pix2Pix）在特定领域的垂直任务上依然具有更高的鲁棒性和可用性。

### 5.2 遇到的问题与解决方案

1. **环境配置与依赖冲突**
   * **问题** ：在 Windows 环境下配置 PyTorch 和 CUDA 环境时，遇到了 SSL 证书验证错误及多版本 Python 环境的依赖冲突。
   * **解决** ：通过配置本地镜像源、在代码中禁用 SSL 验证，并利用 Anaconda 虚拟环境隔离项目依赖，解决了环境配置问题。
2. **预训练模型在线加载失败（网络限制）**
   * **问题** ：在进行对比实验时，原计划通过 Hugging Face API 直接在线下载并加载 Stable Diffusion 官方模型。但由于网络环境限制，代码运行时始终无法建立连接（Connection Timeout）。
   * **解决** ：采取**离线部署（Offline Deployment）**策略。先通过外部网络手动下载完整的模型权重（.bin/.safetensors）及配置文件，将其迁移至本地服务器目录，并将代码中的模型加载路径（`pretrained_model_name_or_path`）修改为本地绝对路径，成功实现了模型的本地化调用。
3. **模型版本兼容性与配置缺失**
   * **问题** ：在手动下载 `stable-diffusion-v1-5` 模型时，由于源仓库版本较旧，缺失了新版 `transformers` 库强制要求的 `preprocessor_config.json` 配置文件（用于 Image Processor 组件）。这导致在加载模型管道（Pipeline）时程序抛出 `OSError` 报错。
   * **解决** ：经排查发现，本实验仅利用模型的图像生成模块（UNet/VAE），并不依赖该预处理配置。因此，通过在模型目录下 **创建一个同名的空白占位文件（Dummy File）** ，成功绕过了库文件的完整性检查机制，在不影响推理结果的前提下解决了兼容性报错。
4. **扩散模型的语义鸿沟（Semantic Gap）**
   * **问题** ：在使用 ControlNet 进行推理时，模型无法正确理解 Cityscapes 的色彩编码（如紫色路面），导致生成结果色彩崩坏。
   * **思考** ：这揭示了通用大模型与特定领域数据之间的协议不匹配。虽然受限于算力无法重新训练 ControlNet，但这验证了针对特定任务训练专用模型（如 Pix2Pix）的必要性。

### 5.3 心得体会

本次实验不仅让我掌握了 GAN 的训练流程，更引发了我对深度学习工程实践的深层思考：

* 指标的欺骗性与感知的真实性：
  在实验初期，我曾困惑于为何模糊的 L1 结果拥有更高的 PSNR 分数。这让我深刻理解到，传统的像素级度量标准（Pixel-level Metrics）往往偏向于“平均化”的模糊结果，而无法反映人眼对“真实感”的定义。在生成任务中，Learning to Percept (学习如何感知) 比 Learning to Match (学习如何匹配像素) 更重要。
* “以数据为中心”的 AI 观 (Data-Centric AI)：
  ControlNet 的失败案例给我上了生动的一课。代码跑通只是第一步，数据的语义协议（Semantic Protocol）是否对齐才是决定模型成败的关键。仅仅拥有强大的预训练权重，如果无法跨越数据集定义的鸿沟（如色彩编码差异），依然无法得到可用的结果。这让我意识到在未来的算法工作中，数据清洗与对齐的重要性不亚于模型结构的设计。
* 模型复杂度的权衡：
  虽然 Diffusion Model 是当下的热点，但 Pix2Pix 用极小的计算代价（相比于 Diffusion 的多次迭代采样）就在特定任务上达到了不错的效果。这提示我在解决实际问题时，不应盲目追求 SOTA（State of the Art），而应根据任务边界和算力预算选择最合适的“奥卡姆剃刀”方案。

# 六、参考文献 (References)

[1] P. Isola, J.-Y. Zhu, T. Zhou, and A. A. Efros, "Image-to-Image Translation with Conditional Adversarial Networks," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* , 2017, pp. 1125-1134.

[2] M. Cordts, M. Omran, S. Ramos, T. Rehfeld, M. Enzweiler, R. Benenson, U. Franke, S. Roth, and B. Schiele, "The Cityscapes Dataset for Semantic Urban Scene Understanding," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* , 2016, pp. 3213-3223.

[3] J. Johnson, A. Alahi, and L. Fei-Fei, "Perceptual Losses for Real-Time Style Transfer and Super-Resolution," in  *European Conference on Computer Vision (ECCV)* , 2016, pp. 694-711.

[4] L. Zhang, A. Rao, and M. Agrawala, "Adding Conditional Control to Text-to-Image Diffusion Models," in  *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)* , 2023, pp. 3836-3847.

[5] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, "High-Resolution Image Synthesis with Latent Diffusion Models," in  *Proceedings **of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*** **, 2022, pp. 10684-10695.**

**[6]** J.-Y. Zhu, T. Park, P. Isola, and A. A. Efros, "pytorch-CycleGAN-and-pix2pix," GitHub repository, 2017. [Online]. Available: [https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix).
