import os
import shutil
import random

def organize_dataset_simple():
    # 设置随机种子以确保可重复性
    random.seed(42)
    
    # 原始数据路径
    raw_data_dir = "build/number_data"
    
    # 检查原始数据是否存在
    if not os.path.exists(raw_data_dir):
        print(f"错误: 原始数据目录 {raw_data_dir} 不存在")
        return
    
    # 创建目标目录结构
    splits = ['train', 'val', 'test']
    for split in splits:
        for digit in range(10):
            os.makedirs(os.path.join(split, str(digit)), exist_ok=True)
    
    print("开始分类数据集...")
    
    # 对每个数字进行分类
    for digit in range(10):
        digit_dir = os.path.join(raw_data_dir, str(digit))
        
        if not os.path.exists(digit_dir):
            print(f"警告: 数字 {digit} 的目录不存在")
            continue
        
        # 获取该数字的所有图片
        image_files = [f for f in os.listdir(digit_dir) if f.endswith('.png')]
        
        if len(image_files) == 0:
            print(f"警告: 数字 {digit} 的目录中没有图片")
            continue
        
        print(f"数字 {digit}: 找到 {len(image_files)} 张图片")
        
        # 随机打乱文件列表
        random.shuffle(image_files)
        
        # 计算划分点
        total_files = len(image_files)
        train_end = int(total_files * 0.7)      # 70% 训练集
        val_end = train_end + int(total_files * 0.15)  # 15% 验证集
        # 剩下的 15% 作为测试集
        
        # 划分文件
        train_files = image_files[:train_end]
        val_files = image_files[train_end:val_end]
        test_files = image_files[val_end:]
        
        # 复制文件到相应目录
        for file in train_files:
            src = os.path.join(digit_dir, file)
            dst = os.path.join('train', str(digit), file)
            shutil.copy2(src, dst)
        
        for file in val_files:
            src = os.path.join(digit_dir, file)
            dst = os.path.join('val', str(digit), file)
            shutil.copy2(src, dst)
        
        for file in test_files:
            src = os.path.join(digit_dir, file)
            dst = os.path.join('test', str(digit), file)
            shutil.copy2(src, dst)
        
        print(f"  训练集: {len(train_files)} 张")
        print(f"  验证集: {len(val_files)} 张") 
        print(f"  测试集: {len(test_files)} 张")
    
    print("\n数据集分类完成！")
    
    # 统计最终数据量
    print("\n最终数据集统计:")
    total_train = 0
    total_val = 0
    total_test = 0
    
    for split in splits:
        for digit in range(10):
            split_digit_dir = os.path.join(split, str(digit))
            if os.path.exists(split_digit_dir):
                count = len([f for f in os.listdir(split_digit_dir) if f.endswith('.png')])
                if split == 'train':
                    total_train += count
                elif split == 'val':
                    total_val += count
                elif split == 'test':
                    total_test += count
    
    total_all = total_train + total_val + total_test
    print(f"训练集: {total_train} 张 ({total_train/total_all*100:.1f}%)")
    print(f"验证集: {total_val} 张 ({total_val/total_all*100:.1f}%)")
    print(f"测试集: {total_test} 张 ({total_test/total_all*100:.1f}%)")
    print(f"总计: {total_all} 张")

if __name__ == "__main__":
    organize_dataset_simple()
