import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn.init as init
import numpy as np
import os
import random
from tqdm import tqdm

# ==========================================
# 1. 定义三种模型结构 (严格适配你的维度参数)
# ==========================================

def _initialize_weights(module):
    """
        初始化卷积层/全连接层/批归一化层的权重和偏置
        - Conv2d/Linear：Xavier均匀初始化权重，偏置初始化为0
        - BatchNorm2d：权重初始化为1，偏置初始化为0
        """
    for m in module.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            init.xavier_uniform_(m.weight) # Xavier初始化：保持前向/反向传播梯度幅度一致
            if m.bias is not None: init.constant_(m.bias, 0) # 偏置初始化为0
        elif isinstance(m, nn.BatchNorm2d):
            init.constant_(m.weight, 1); init.constant_(m.bias, 0) # BN层权重初始化为1 # BN层偏置初始化为0

class StockCNN5d(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.01), nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(64, 128, kernel_size=(5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.01), nn.MaxPool2d(kernel_size=(2, 1))
        )
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(15360, 2))
        _initialize_weights(self)
    def forward(self, x): return self.fc(self.net(x).view(x.size(0), -1))

class StockCNN20d(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, (5, 3), stride=(3, 1), dilation=(2, 1), padding=(12, 1)),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1), stride=(2, 1))
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, (5, 3), stride=(3, 1), dilation=(2, 1), padding=(12, 1)),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1), stride=(2, 1))
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, (5, 3), stride=(3, 1), dilation=(2, 1), padding=(12, 1)),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1), stride=(2, 1))
        )
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(46080, 2))
        _initialize_weights(self)
    def forward(self, x):
        x = self.block1(x); x = self.block2(x); x = self.block3(x)
        return self.fc(x.view(x.size(0), -1))

class StockCNN60d(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 64, (5, 3), stride=(3, 1), dilation=(3, 1), padding=(6, 1)),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1), stride=(2, 1))
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, (5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1), stride=(2, 1))
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, (5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1), stride=(2, 1))
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(256, 512, (5, 3), stride=1, padding=(2, 1)),
            nn.BatchNorm2d(512), nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1), stride=(2, 1))
        )
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(184320, 2))
        _initialize_weights(self)

    def forward(self, x):
        x = self.block1(x); x = self.block2(x); x = self.block3(x); x = self.block4(x)
        return self.fc(x.view(x.size(0), -1))


# ==========================================
# 2. 通用 Dataset (支持不同窗口)
# ==========================================
class StockDataset(Dataset):
    def __init__(self, npy_dir, window, start_date='2015-01-01', end_date='2019-12-31'):
        self.npy_dir = npy_dir
        self.window = window
        sub_dir = os.path.join(npy_dir, window)

        files = [f for f in os.listdir(sub_dir) if f.endswith('_X.npy')]
        self.all_pos_indices = []
        self.all_neg_indices = []

        for f in tqdm(files, desc=f"Reading Labels for {window}"):
            code = f.replace('_X.npy', '')
            # 读取日期和标签
            dates = np.load(os.path.join(sub_dir, f"{code}_dates.npy"), allow_pickle=True)
            labels = np.load(os.path.join(sub_dir, f"{code}_y.npy"))

            # 找到在训练区间内的实际内部索引 (0, 1, 2...)
            valid_mask = (dates >= start_date) & (dates <= end_date)
            # np.where 返回的是该元素在 dates/labels 数组中的【真实索引位置】
            valid_indices = np.where(valid_mask)[0]

            for npy_idx in valid_indices:
                # 记录：股票代码，在 .npy 文件中的实际索引号，标签
                item = (code, npy_idx, labels[npy_idx])
                if labels[npy_idx] == 1:
                    self.all_pos_indices.append(item)
                else:
                    self.all_neg_indices.append(item)

        self.samples = []

    def sample_data(self, seed):
        min_size = min(len(self.all_pos_indices), len(self.all_neg_indices))
        if seed is not None:
            random.seed(seed)

        self.samples = random.sample(self.all_pos_indices, min_size) + \
                       random.sample(self.all_neg_indices, min_size)
        random.shuffle(self.samples)
        print(f"Resampled dataset with seed {seed}: Total {len(self.samples)} images.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        code, npy_idx, label = self.samples[idx]

        # 每次读取都只加载自己需要的那个矩阵，防止内存爆炸
        x_path = os.path.join(self.npy_dir, self.window, f"{code}_X.npy")
        x_mmap = np.load(x_path, mmap_mode='r')

        # 【关键修正】：使用 npy_idx 而不是 row_num，确保图片和标签绝对对齐！
        img = x_mmap[npy_idx]

        # 归一化必须保留！
        img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return img_tensor, label_tensor
# ==========================================
# 3. 自动化训练引擎 多模型+多轮训练+早停+模型保存
# ==========================================
if __name__ == "__main__":
    # 步骤1：设备自动选择（CUDA→MPS→CPU）
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # 步骤2：定义训练任务（3种窗口+对应模型）
    tasks = [
        {'window': '5d', 'model_class': StockCNN5d, 'save_prefix': 'stock_cnn_5d'},
        {'window': '20d', 'model_class': StockCNN20d, 'save_prefix': 'stock_cnn_20d'},
        {'window': '60d', 'model_class': StockCNN60d, 'save_prefix': 'stock_cnn_60d'}
    ]
    # 遍历每个任务（5d/20d/60d
    for task in tasks:
        # 移到循环外面：耗时读取只做 1 次！
        full_dataset = StockDataset(npy_dir='./stock_images', window=task['window'])

        for run_idx in range(1, 6):
            print(f"\nTask: {task['window']} | Run: {run_idx}/5")

            # 瞬间完成 50/50 的打乱抽样
            full_dataset.sample_data(seed=run_idx)

            # 【关键修改】：控制 torch 的随机生成器，确保 70/30 的划分每次 run 也不一样
            # 但传入 run_idx 作为种子，是为了保证你这 5 次实验是可以完美复现的
            train_size = int(0.7 * len(full_dataset))
            val_size = len(full_dataset) - train_size
            generator = torch.Generator().manual_seed(run_idx)
            train_ds, val_ds = random_split(full_dataset, [train_size, val_size], generator=generator)

            # DataLoader 参数不变
            train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=8, pin_memory=True,
                                      prefetch_factor=2)
            val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=8, pin_memory=True,
                                    prefetch_factor=2)

            # 模型初始化（其实每次实例化模型，它的初始权重也会因为随机状态而稍微不同，这正是 Ensembling 想要的）
            model = task['model_class']().to(device)

            # 【恢复原论文参数】：严格保持 1e-5
            optimizer = optim.Adam(model.parameters(), lr=1e-5)
            criterion = nn.CrossEntropyLoss()

            best_val_loss, early_stop_counter = float('inf'), 0
            save_path = f"{task['save_prefix']}_run{run_idx}.pth"

            # 步骤4：单轮训练（最多50个epoch）
            for epoch in range(50):
                model.train()
                train_loss = 0.0  # <--- 增加这行
                for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/50 [Train]", leave=False):  # <--- 加个进度条
                    imgs, labels = imgs.to(device), labels.to(device)
                    optimizer.zero_grad()
                    #PyTorch 不会把上一轮计算的梯度“覆盖掉”，而是把新算出来的梯度加到 .grad 属性里
                    #所以这里要在每次 backward 前清空旧的梯度，保证本轮梯度是纯的
                    #这里的“累加”是故意需要的，目的是模拟大 batch 的真实梯度总和 但常规的单 batch 训练，你就必须每次清空，否则白学了

                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    train_loss += loss.item()  # <--- 记录训练loss

                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for imgs, labels in val_loader:
                        imgs, labels = imgs.to(device), labels.to(device)
                        val_loss += criterion(model(imgs), labels).item()

                avg_train_loss = train_loss / len(train_loader)
                avg_val_loss = val_loss / len(val_loader)

                # <--- 打印出当前 Epoch 的结果 --->
                print(f"Epoch [{epoch + 1}/50] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

                # 【恢复原论文参数】：严格遵守 2个 epoch 不降就停止
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    early_stop_counter = 0
                    torch.save(model.state_dict(), save_path)
                    #早停触发时，我们回退到历史最优模型，而不是用最后那个可能已经过拟合的模型 # 只在创新低时触发
                else:
                    early_stop_counter += 1
                    if early_stop_counter >= 2:  # 原论文作者的设定
                        print(f"Early stopping at epoch {epoch + 1}")
                        break

            print(f" Saved: {save_path}")

    print("\n 所有任务（3种规格 x 5次实验）已全部完成！")