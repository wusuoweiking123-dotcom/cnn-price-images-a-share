import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# ==========================================
# ⚙️ 全局配置
# ==========================================
WINDOW = '60d'
START_DATE = '2020-01-01'
NPY_DIR = './us_stock_images'
OUTPUT_FILENAME = f'cnn_{WINDOW}_predictions_US_2020_2024.csv'

# 🚀 开启顶配 CuDNN 加速，释放 5090 性能
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


# ==========================================
# 1. 定义模型结构 (A 股训练时的完整 60d 架构)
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

        # 注意：此处移除了 _initialize_weights(self)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.fc(x.view(x.size(0), -1))


# ==========================================
# 2. 执行流水线推理 (逐只股票无缝吞吐)
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用推理设备: {device} | 当前预测窗口: {WINDOW}")

    MODEL_PATHS = [f'stock_cnn_60d_run{i}.pth' for i in range(1, 6)]
    models = []
    for path in MODEL_PATHS:
        if os.path.exists(path):
            print(f"正在预加载 A 股 60d 权重: {path}")
            model = StockCNN60d().to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            models.append(model)
        else:
            print(f"⚠️ 警告: 未找到模型 {path}，将跳过该集成节点。")

    if len(models) == 0:
        raise ValueError("未找到任何预训练模型权重，推理中止！")

    target_dir = os.path.join(NPY_DIR, WINDOW)
    if not os.path.exists(target_dir):
        raise FileNotFoundError(f"未找到特征目录: {target_dir}")

    files = [f for f in os.listdir(target_dir) if f.endswith('_X.npy')]
    print(f"📦 成功扫描到 {len(files)} 只美股的特征矩阵，开始流式推理...")

    res_dates = []
    res_codes = []
    res_probs = []

    with torch.no_grad():
        for f in tqdm(files, desc=f"US Cross-Market Predicting ({WINDOW})"):
            code = f.replace('_X.npy', '')

            try:
                imgs = np.load(os.path.join(target_dir, f))
                dates = np.load(os.path.join(target_dir, f"{code}_dates.npy"), allow_pickle=True)
            except Exception as e:
                print(f"\n[Error] 读取股票 {code} 数据破损，跳过: {e}")
                continue

            mask = (dates >= START_DATE) & (dates <= '2024-12-31')
            if not np.any(mask):
                continue

            sub_imgs = imgs[mask]
            sub_dates = dates[mask]

            tensor_imgs = torch.from_numpy(sub_imgs.astype(np.float32) / 255.0).unsqueeze(1).to(device)

            stock_probs_sum = np.zeros(len(sub_dates))
            for model in models:
                outputs = model(tensor_imgs)
                # 依然是提取预测未来收益率大于 0 的概率
                prob = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                stock_probs_sum += prob

            stock_final_probs = stock_probs_sum / len(models)

            res_dates.extend(sub_dates)
            res_codes.extend([code] * len(sub_dates))
            res_probs.extend(stock_final_probs)

    print("\n正在生成美股跨市场综合预测报表...")
    df_results = pd.DataFrame({
        'date': res_dates,
        'code': res_codes,
        'prob': res_probs
    })

    df_results = df_results.sort_values(['date', 'code'])
    df_results.to_csv(OUTPUT_FILENAME, index=False)

    print(f"🎉 跨市场预测彻底成功！总计处理 {len(df_results)} 个预测点。结果已存入数据盘: {OUTPUT_FILENAME}")