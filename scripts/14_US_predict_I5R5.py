import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# ==========================================
# ⚙️ 全局配置（跑20d和60d时只需改这里）
# ==========================================
WINDOW = '5d'  # 可选 '5d', '20d', '60d'
START_DATE = '2020-01-01'
NPY_DIR = './us_stock_images'
OUTPUT_FILENAME = f'cnn_{WINDOW}_predictions_US_2020_2024.csv'

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True # 你的输入尺寸固定，开启 benchmark 会极大加速


# ==========================================
# 1. 定义模型结构 (保持与A股完全一致)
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
# 2. 执行流水线推理 (逐只股票无缝吞吐)
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"正在使用推理设备: {device} | 当前预测窗口: {WINDOW}")

    # A. 一次性把 5 个 A 股模型全部加载到显存中 (模型很小，5090显存绰绰有余)
    MODEL_PATHS = [f'stock_cnn_5d_run{i}.pth' for i in range(1, 6)]
    models = []
    for path in MODEL_PATHS:
        if os.path.exists(path):
            print(f"正在预加载 A 股权重: {path}")
            model = StockCNN5d().to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            models.append(model)
        else:
            print(f"⚠️ 警告: 未找到模型 {path}，将跳过该集成节点。")

    if len(models) == 0:
        raise ValueError("未找到任何预训练模型权重，推理中止！")

    # B. 扫描目标特征文件夹
    target_dir = os.path.join(NPY_DIR, WINDOW)
    if not os.path.exists(target_dir):
        raise FileNotFoundError(f"未找到特征目录: {target_dir}")

    files = [f for f in os.listdir(target_dir) if f.endswith('_X.npy')]
    print(f"📦 成功扫描到 {len(files)} 只美股的特征矩阵，开始流式推理...")

    # 用于高效收集最终结果的扁平化列表
    res_dates = []
    res_codes = []
    res_probs = []

    # C. 核心流式循环：每次只处理一只股票，内存占用恒定为常数
    with torch.no_grad():
        for f in tqdm(files, desc=f"US Cross-Market Predicting ({WINDOW})"):
            code = f.replace('_X.npy', '')

            # 动态加载单只股票数据
            try:
                imgs = np.load(os.path.join(target_dir, f))
                dates = np.load(os.path.join(target_dir, f"{code}_dates.npy"), allow_pickle=True)
            except Exception as e:
                print(f"\n[Error] 读取股票 {code} 数据破损，跳过: {e}")
                continue

            # 日期过滤掩码
            mask = (dates >= START_DATE) & (dates <= '2024-12-31')
            if not np.any(mask):
                continue

            sub_imgs = imgs[mask]
            sub_dates = dates[mask]

            # 构筑 Tensor 并做归一化，形状转换为 (N, 1, H, W)
            tensor_imgs = torch.from_numpy(sub_imgs.astype(np.float32) / 255.0).unsqueeze(1).to(device)

            # 运行集成预测（直接在显存内部累加 5 个模型的概率值）
            stock_probs_sum = np.zeros(len(sub_dates))
            for model in models:
                outputs = model(tensor_imgs)
                prob = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                stock_probs_sum += prob

            # 计算多模型平均概率
            stock_final_probs = stock_probs_sum / len(models)

            # 迅速将轻量文本数据追加到全局列表中
            res_dates.extend(sub_dates)
            res_codes.extend([code] * len(sub_dates))
            res_probs.extend(stock_final_probs)

    # D. 聚合生成最终报表并保存
    print("\n正在生成美股跨市场综合预测报表...")
    df_results = pd.DataFrame({
        'date': res_dates,
        'code': res_codes,
        'prob': res_probs
    })

    df_results = df_results.sort_values(['date', 'code'])
    df_results.to_csv(OUTPUT_FILENAME, index=False)

    print(f"🎉 跨市场预测彻底成功！总计处理 {len(df_results)} 个预测点。结果已存入数据盘: {OUTPUT_FILENAME}")