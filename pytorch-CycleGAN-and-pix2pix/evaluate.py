import os
import cv2
import numpy as np
import argparse
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
from tqdm import tqdm

def evaluate(results_dir):
    files = os.listdir(results_dir)
    
    # === 关键修改点 ===
    # 根据你的截图：
    # 生成图是 _fake_B.png
    # 真实图是 _real_B.png (右边那张图)
    
    fake_suffix = "_fake_B.png" 
    real_suffix = "_real_B.png" # <--- 之前是 _real_A.png，改成了 _real_B.png

    psnr_list = []
    ssim_list = []
    mae_list = []

    print(f"正在评估文件夹: {results_dir}")
    print(f"比较对象: [生成]{fake_suffix} vs [真值]{real_suffix}")

    count = 0
    # 过滤出所有 fake_B 的文件
    fake_files = [f for f in files if f.endswith(fake_suffix)]

    for file in tqdm(fake_files):
        name_prefix = file.replace(fake_suffix, "")
        real_file = name_prefix + real_suffix
        
        fake_path = os.path.join(results_dir, file)
        real_path = os.path.join(results_dir, real_file)
        
        # 如果对应的真值图不存在，就跳过
        if not os.path.exists(real_path):
            continue
            
        # 读取图片
        img_fake = cv2.imread(fake_path)
        img_real = cv2.imread(real_path)
        
        # 确保大小一致
        if img_fake.shape != img_real.shape:
            img_real = cv2.resize(img_real, (img_fake.shape[1], img_fake.shape[0]))

        # 计算 MAE (L1 Error)
        fake_norm = img_fake.astype(np.float32) / 255.0
        real_norm = img_real.astype(np.float32) / 255.0
        mae = np.mean(np.abs(fake_norm - real_norm))
        mae_list.append(mae)

        # 计算 PSNR
        p_val = psnr_metric(img_real, img_fake, data_range=255)
        psnr_list.append(p_val)

        # 计算 SSIM
        s_val = ssim_metric(img_real, img_fake, data_range=255, channel_axis=2, win_size=7)
        ssim_list.append(s_val)
        
        count += 1

    print("\n" + "="*30)
    print("✨ 最终评估结果 ✨")
    print("="*30)
    print(f"处理图片数量: {count}")
    print(f"平均 MAE  (越低越好): {np.mean(mae_list):.4f}")
    print(f"平均 PSNR (越高越好): {np.mean(psnr_list):.4f}")
    print(f"平均 SSIM (越高越好): {np.mean(ssim_list):.4f}")
    print("="*30)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir', type=str, default='./results/cityscapes_pix2pix/val_latest/images', help='path to results')
    args = parser.parse_args()
    
    evaluate(args.dir)