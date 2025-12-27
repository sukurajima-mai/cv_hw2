# Course Project: Image-to-Image Translation (Cityscapes)

> 课程名称：计算机视觉 | 学生姓名：程逸雷 曹相阳| 学号：1120231315 1120233161

This repository is a fork of [pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix), adapted for the Cityscapes label-to-photo task.

## 📂 Key Modifications (核心改动说明)

### 1. Custom Evaluation Scripts (新增评测代码)

I implemented custom scripts to calculate FID/PSNR/SSIM and visualize losses:

- `evaluate.py`: Main evaluation script for calculating metrics on the validation set.
- `prepare_fid.py`: Pre-processing script for FID calculation.
- `plot_loss.py`: Utility to parse logs and plot training curves.

### 2. VGG Loss Integration (模型修改)

To experiment with Perceptual Loss (as mentioned in Report Section 4.3), I modified the following files:

- `models/pix2pix_model.py`: Added VGG loss calculation in `backward_G`.
- `models/networks.py`: Added VGG19 feature extractor network.
- `options/base_options.py`: Added arguments for VGG loss weights.

## 🚀 How to Run (运行指南)

### Train Baseline (Pix2Pix)

```bash
cd pytorch-CycleGAN-and-pix2pix
python train.py --dataroot ./datasets/cityscapes --name cityscapes_pix2pix --model pix2pix --direction BtoA
```
