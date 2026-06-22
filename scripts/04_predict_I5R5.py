import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 开启 CuDNN 底层算法自动优化，极大加速固定尺寸的 CNN 推理
torch.backends.cudnn.benchmark = True


# ==========================================
# 1. 定义模型结构 (需与 train_all_models.py 严格一致)
# ==========================================
class StockCNN5d(nn.Module):
    def __init__(self):
        super(StockCNN5d, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.01),
            nn.MaxPool2d(kernel_size=(2, 1)),

            nn.Conv2d(64, 128, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.01),
            nn.MaxPool2d(kernel_size=(2, 1))
        )

        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 8 * 15, 2)
        )

    def forward(self, x):
        x = self.net(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ==========================================
# 2. 预测专用 Dataset (大幅优化内存和读取速度)
# ==========================================
class PredictionDataset(Dataset):
    def __init__(self, npy_dir, window='5d', test_start='2020-01-01'):
        sub_dir = os.path.join(npy_dir, window)

        if not os.path.exists(sub_dir):
            raise FileNotFoundError(f"未找到: {sub_dir}")

        files = [f for f in os.listdir(sub_dir) if f.endswith('_X.npy')]
        print(f"📦 正在扫描测试样本 (From {test_start})...")

        all_imgs = []
        all_dates = []
        all_codes = []

        for f in tqdm(files):
            code = f.replace('_X.npy', '')
            # 使用 mmap_mode='r' 避免加载不必要的数据
            imgs = np.load(os.path.join(sub_dir, f), mmap_mode='r')
            dates = np.load(os.path.join(sub_dir, f"{code}_dates.npy"), mmap_mode='r', allow_pickle=True)

            # 仅筛选测试区间的样本
            mask = (dates >= test_start) & (dates <= '2025-12-31')
            if np.any(mask):
                all_imgs.append(imgs[mask])
                all_dates.append(dates[mask])
                all_codes.extend([code] * np.sum(mask))

        print("正在合并数据矩阵 (将大幅提升推理速度)...")
        # 直接合并为连续的 numpy 矩阵
        self.images = np.concatenate(all_imgs, axis=0)
        self.dates = np.concatenate(all_dates, axis=0)
        self.codes = np.array(all_codes)
        print(f"提取完成，共 {len(self.codes)} 个预测点。")

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, idx):
        # 归一化并增加通道维
        img = torch.from_numpy(self.images[idx].astype(np.float32) / 255.0).unsqueeze(0)
        return img, self.dates[idx], self.codes[idx]


# ==========================================
# 3. 执行推理 (集成 5 次训练的结果)
# ==========================================
if __name__ == "__main__":
    # 【修复致命Bug】：正确识别你的 5090 显卡！
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"正在使用推理设备: {device}")

    NPY_DIR = './stock_images'
    MODEL_PATHS = [f'stock_cnn_5d_run{i}.pth' for i in range(1, 6)]

    # A. 准备数据
    test_dataset = PredictionDataset(npy_dir=NPY_DIR, window='5d', test_start='2020-01-01')

    # 【性能拉满】：5090 专属配置 -> Batch Size=2048, 并发线程=8, 显存锁存(pin_memory)=True
    test_loader = DataLoader(
        test_dataset,
        batch_size=2048,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    # B. 运行集成预测
    all_probs_sum = None
    all_dates = []
    all_codes = []

    valid_model_count = 0

    for path in MODEL_PATHS:
        if not os.path.exists(path):
            print(f" 警告: 未找到模型文件 {path}，跳过。")
            continue

        valid_model_count += 1
        print(f"正在使用模型加载并预测: {path}")

        model = StockCNN5d().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()

        current_run_probs = []

        with torch.no_grad():
            for imgs, dates, codes in tqdm(test_loader, desc=f"Inference Run {valid_model_count}"):
                # 设置 non_blocking=True 让数据拷贝和 GPU 计算异步进行，速度更快
                imgs = imgs.to(device, non_blocking=True)

                outputs = model(imgs)
                prob = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                current_run_probs.extend(prob)

                # 仅在第一轮循环时记录日期和代码，保证对齐
                if all_probs_sum is None:
                    all_dates.extend(dates)
                    all_codes.extend(codes)

        if all_probs_sum is None:
            all_probs_sum = np.array(current_run_probs)
        else:
            all_probs_sum += np.array(current_run_probs)

    # C. 取实际成功实验的平均值
    if valid_model_count == 0:
        raise ValueError(" 未找到任何模型，预测中止！")

    final_probs = all_probs_sum / valid_model_count

    # D. 保存符合回测格式的 CSV
    df_results = pd.DataFrame({
        'date': all_dates,
        'code': all_codes,
        'prob': final_probs
    })

    # 按时间和代码排序，方便后续回测对齐
    df_results = df_results.sort_values(['date', 'code'])
    df_results.to_csv('cnn_5d_predictions_2020_2025.csv', index=False)
    print(f"集成了 {valid_model_count} 个模型，结果已存入 cnn_5d_predictions_2020_2025.csv")