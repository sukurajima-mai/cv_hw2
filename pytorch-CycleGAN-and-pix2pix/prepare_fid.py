import os
import shutil
from tqdm import tqdm

# === 配置路径 ===
# 你的结果文件夹 (混杂着 fake_B 和 real_B)
source_dir = './results/cityscapes_pix2pix/val_latest/images'

# 我们要创建的两个临时文件夹
target_real = './fid_stats/real'
target_fake = './fid_stats/fake'

def prepare_folders():
    # 如果文件夹不存在，就创建
    os.makedirs(target_real, exist_ok=True)
    os.makedirs(target_fake, exist_ok=True)
    
    print(f"正在从 {source_dir} 整理图片...")
    
    files = os.listdir(source_dir)
    count = 0
    
    for file in tqdm(files):
        src_path = os.path.join(source_dir, file)
        
        # 1. 提取生成的图 (fake_B)
        if file.endswith('_fake_B.png'):
            dst_path = os.path.join(target_fake, file)
            shutil.copy(src_path, dst_path)
            count += 1
            
        # 2. 提取真实的图 (real_B)
        elif file.endswith('_real_B.png'):
            dst_path = os.path.join(target_real, file)
            shutil.copy(src_path, dst_path)
            
    print(f"✅ 整理完成！共处理 {count} 对图片。")
    print(f"真实图在: {target_real}")
    print(f"生成图在: {target_fake}")

if __name__ == '__main__':
    prepare_folders()