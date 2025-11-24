import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import cv2
import os
import numpy as np
import time

print("开始最小化训练...")

# 1. 定义数据集类
class DigitDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # 遍历0-9每个数字文件夹，收集图片路径和标签
        for digit in range(10):
            digit_dir = os.path.join(data_dir, str(digit))
            if not os.path.exists(digit_dir):
                print(f"警告: 目录 {digit_dir} 不存在")
                continue
                
            for img_name in os.listdir(digit_dir):
                if img_name.endswith('.png'):
                    self.image_paths.append(os.path.join(digit_dir, img_name))
                    self.labels.append(digit)
        
        print(f"从 {data_dir} 加载了 {len(self.image_paths)} 张图片")
                    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 读取图像并转为灰度图
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"错误: 无法读取图像 {img_path}")
            # 创建一个黑色图像作为占位符
            image = np.zeros((128, 128), dtype=np.uint8)
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

# 2. 简化版的CNN模型（更快训练）
class SimpleDigitCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleDigitCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            # 第一层卷积
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            # 第二层卷积
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),

            # 第三层卷积
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128 * 16 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# 3. 训练函数 - 完全最小化版本
def train():
    # 设备配置 (使用CPU)
    device = torch.device('cpu')
    print(f'使用设备: {device}')
    start_time = time.time()
    
    # 简单的数据预处理
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # 检查数据集是否存在
    if not os.path.exists('train') or not os.path.exists('val') or not os.path.exists('test'):
        print("错误: 请先运行数据集分类脚本!")
        print("运行: python3 organize_dataset_simple.py")
        return
    
    # 加载数据集
    print("加载训练集...")
    train_dataset = DigitDataset('train', transform=transform)
    
    print("加载验证集...")
    val_dataset = DigitDataset('val', transform=transform)
    
    print("加载测试集...")
    test_dataset = DigitDataset('test', transform=transform)
    
    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    print(f"训练集: {len(train_dataset)} 张图片")
    print(f"验证集: {len(val_dataset)} 张图片")
    print(f"测试集: {len(test_dataset)} 张图片")
    
    # 初始化模型、损失函数和优化器
    model = SimpleDigitCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 训练循环
    num_epochs = 20
    best_accuracy = 0
    
    print("\n开始训练...")
    print("=" * 50)
    
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        # 训练阶段
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            # 前向传播
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        # 评估模型在验证集上
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)
        epoch_time = time.time() - epoch_start
        
        # 打印训练进度
        progress_bar = "█" * int(accuracy / 5) + "░" * (20 - int(accuracy / 5))
        print(f'Epoch {epoch+1:2d}/{num_epochs} | Loss: {avg_loss:.4f} | Acc: {accuracy:6.2f}% | Time: {epoch_time:.1f}s')
        print(f'            [{progress_bar}]')
        
        # 保存最佳模型
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), 'digit_model_best.pth')
            print(f'            ✅ 保存最佳模型!')
    
    # 保存最终模型
    torch.save(model.state_dict(), 'digit_model_final.pth')
    
    total_time = time.time() - start_time
    print("=" * 50)
    print(f'训练完成! 总用时: {total_time/60:.1f}分钟')
    print(f'最佳验证集准确率: {best_accuracy:.2f}%')
    
    # 在测试集上评估最终模型
    print("\n在测试集上评估最终模型...")
    model.load_state_dict(torch.load('digit_model_best.pth'))
    model.eval()
    
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
    
    test_accuracy = 100 * test_correct / test_total
    print(f'测试集准确率: {test_accuracy:.2f}%')
    
    # 生成简单的文本报告
    print("\n" + "=" * 50)
    print("训练总结:")
    print(f"• 训练集大小: {len(train_dataset)} 张")
    print(f"• 验证集大小: {len(val_dataset)} 张")
    print(f"• 测试集大小: {len(test_dataset)} 张")
    print(f"• 最佳验证准确率: {best_accuracy:.2f}%")
    print(f"• 最终测试准确率: {test_accuracy:.2f}%")
    print(f"• 训练总时间: {total_time/60:.1f} 分钟")
    print("• 保存的模型: digit_model_best.pth, digit_model_final.pth")
    print("=" * 50)

if __name__ == '__main__':
    train()
