import matplotlib.pyplot as plt
import re
import argparse
import os
import numpy as np

def parse_log(log_path):
    """
    读取 Pix2Pix 的 loss_log.txt 文件，提取 epoch 和各项 loss
    """
    if not os.path.exists(log_path):
        print(f"❌ 找不到文件: {log_path}")
        return None

    # 初始化存储字典
    data = {
        'epoch': [],
        'G_GAN': [],
        'G_L1': [],
        'D_real': [],
        'D_fake': []
    }

    # 读取文件
    with open(log_path, 'r') as f:
        for line in f:
            # 典型日志格式:
            # (epoch: 1, iters: 100, time: 0.1, data: 0.2) G_GAN: 1.234 G_L1: 2.345 D_real: 0.123 D_fake: 0.123
            if "G_GAN" not in line:
                continue

            # 使用正则提取数值
            try:
                epoch = int(re.search(r'epoch:\s*(\d+)', line).group(1))
                g_gan = float(re.search(r'G_GAN:\s*([\d\.]+)', line).group(1))
                g_l1 = float(re.search(r'G_L1:\s*([\d\.]+)', line).group(1))
                d_real = float(re.search(r'D_real:\s*([\d\.]+)', line).group(1))
                d_fake = float(re.search(r'D_fake:\s*([\d\.]+)', line).group(1))

                data['epoch'].append(epoch)
                data['G_GAN'].append(g_gan)
                data['G_L1'].append(g_l1)
                data['D_real'].append(d_real)
                data['D_fake'].append(d_fake)
            except Exception as e:
                continue # 跳过解析失败的行
    
    return data

def smooth(scalars, weight=0.8):
    """
    平滑曲线，让图更好看 (类似 TensorBoard 的 smoothing)
    """
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def plot_single_model(log_path, output_name="training_curve.png"):
    """
    画单个模型的训练曲线
    """
    data = parse_log(log_path)
    if not data: return

    epochs = data['epoch']
    
    plt.figure(figsize=(12, 5))

    # 子图1: 生成器损失 (G_GAN 和 G_L1)
    plt.subplot(1, 2, 1)
    plt.plot(epochs, smooth(data['G_GAN']), label='G_GAN Loss', alpha=0.8)
    plt.plot(epochs, smooth(data['G_L1']), label='G_L1 Loss', alpha=0.8)
    plt.title("Generator Losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 子图2: 判别器损失 (D_real 和 D_fake)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, smooth(data['D_real']), label='D_real', alpha=0.8)
    plt.plot(epochs, smooth(data['D_fake']), label='D_fake', alpha=0.8)
    plt.title("Discriminator Losses")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_name, dpi=300)
    print(f"✅ 图片已保存: {output_name}")

if __name__ == "__main__":
    # 这里修改你的 log 路径！
    # 你的 log 应该在: ./checkpoints/cityscapes_pix2pix/loss_log.txt
    my_log_path = "./checkpoints/cityscapes_pix2pix/loss_log.txt"
    
    plot_single_model(my_log_path)