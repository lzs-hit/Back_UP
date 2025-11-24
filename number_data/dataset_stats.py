import os
import matplotlib.pyplot as plt

def analyze_dataset():
    splits = ['train', 'val', 'test']
    digits = [str(i) for i in range(10)]
    
    # 收集统计数据
    stats = {}
    for split in splits:
        stats[split] = {}
        for digit in digits:
            digit_dir = os.path.join(split, digit)
            if os.path.exists(digit_dir):
                count = len([f for f in os.listdir(digit_dir) if f.endswith('.png')])
                stats[split][digit] = count
            else:
                stats[split][digit] = 0
    
    # 打印统计信息
    print("数据集分布统计:")
    print("=" * 50)
    
    for split in splits:
        print(f"\n{split.upper()} 集:")
        total = sum(stats[split].values())
        for digit in digits:
            count = stats[split][digit]
            percentage = (count / total * 100) if total > 0 else 0
            print(f"  数字 {digit}: {count} 张 ({percentage:.1f}%)")
        print(f"  总计: {total} 张")
    
    # 绘制分布图
    plt.figure(figsize=(15, 5))
    
    for i, split in enumerate(splits, 1):
        plt.subplot(1, 3, i)
        counts = [stats[split][digit] for digit in digits]
        plt.bar(digits, counts)
        plt.title(f'{split.upper()} 集分布')
        plt.xlabel('数字')
        plt.ylabel('图片数量')
        
        # 在柱子上显示数量
        for j, count in enumerate(counts):
            plt.text(j, count + max(counts)*0.01, str(count), 
                    ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('dataset_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    analyze_dataset()
