import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 开启 CuDNN 底层算法自动优化
torch.backends.cudnn.benchmark = True

# ==========================================
# 1. 定义模型结构 (60d 专属网络架构)
# ==========================================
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

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.fc(x.view(x.size(0), -1))

# ==========================================
# 2. 预测专用 Dataset
# ==========================================
class PredictionDataset(Dataset):
    def __init__(self, npy_dir, window='60d', test_start='2020-01-01'):
        sub_dir = os.path.join(npy_dir, window)

        if not os.path.exists(sub_dir):
            raise FileNotFoundError(f"未找到: {sub_dir}")

        files = [f for f in os.listdir(sub_dir) if f.endswith('_X.npy')]
        print(f"📦 正在扫描测试样本 (From {test_start}, Window: {window})...")

        all_imgs = []
        all_dates = []
        all_codes = []

        for f in tqdm(files):
            code = f.replace('_X.npy', '')
            imgs = np.load(os.path.join(sub_dir, f), mmap_mode='r')
            dates = np.load(os.path.join(sub_dir, f"{code}_dates.npy"), mmap_mode='r', allow_pickle=True)

            mask = (dates >= test_start) & (dates <= '2025-12-31')
            if np.any(mask):
                all_imgs.append(imgs[mask])
                all_dates.append(dates[mask])
                all_codes.extend([code] * np.sum(mask))

        print("🔄 正在合并数据矩阵 (警告: 60d 图像尺寸为 96x180，极为耗费内存，请耐心等待)...")
        self.images = np.concatenate(all_imgs, axis=0)
        self.dates = np.concatenate(all_dates, axis=0)
        self.codes = np.array(all_codes)
        print(f"✅ 提取完成，共 {len(self.codes)} 个预测点。")

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx].astype(np.float32) / 255.0).unsqueeze(0)
        return img, self.dates[idx], self.codes[idx]

# ==========================================
# 3. 执行推理
# ==========================================
if __name__ == "__main__":
    # 【彻底修复】正确识别 5090 显卡
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"💻 正在使用推理设备: {device} (确保显示 cuda)")

    NPY_DIR = './stock_images'
    MODEL_PATHS = [f'stock_cnn_60d_run{i}.pth' for i in range(1, 6)]

    test_dataset = PredictionDataset(npy_dir=NPY_DIR, window='60d', test_start='2020-01-01')

    # 【极限加速配置】Batch Size 512，避免60d图块占满32GB显存，同时跑满性能
    test_loader = DataLoader(
        test_dataset,
        batch_size=512,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    all_probs_sum = None
    all_dates = []
    all_codes = []
    valid_model_count = 0

    for path in MODEL_PATHS:
        if not os.path.exists(path):
            print(f"⚠️ 警告: 未找到模型文件 {path}，跳过。")
            continue

        valid_model_count += 1
        print(f"🚀 正在使用模型加载并预测: {path}")

        model = StockCNN60d().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()

        current_run_probs = []

        with torch.no_grad():
            for imgs, dates, codes in tqdm(test_loader, desc=f"Inference Run {valid_model_count}"):
                # 【异步内存拷贝】释放速度潜力
                imgs = imgs.to(device, non_blocking=True)
                outputs = model(imgs)
                prob = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                current_run_probs.extend(prob)

                if all_probs_sum is None:
                    all_dates.extend(dates)
                    all_codes.extend(codes)

        if all_probs_sum is None:
            all_probs_sum = np.array(current_run_probs)
        else:
            all_probs_sum += np.array(current_run_probs)

    if valid_model_count == 0:
        raise ValueError("❌ 未找到任何模型，预测中止！")

    final_probs = all_probs_sum / valid_model_count

    df_results = pd.DataFrame({
        'date': all_dates,
        'code': all_codes,
        'prob': final_probs
    })

    df_results = df_results.sort_values(['date', 'code'])
    save_csv_path = 'cnn_60d_predictions_2020_2025.csv'
    df_results.to_csv(save_csv_path, index=False)
    print(f"✅ 预测完成！集成了 {valid_model_count} 个模型，结果已存入 {save_csv_path}")