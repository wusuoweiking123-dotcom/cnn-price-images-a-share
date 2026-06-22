import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# ==========================================
# ⚙️ 5090 专属底层加速配置
# ==========================================
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = False  # 必须为 False，防止变长序列导致 5090 频繁重编译
torch.set_float32_matmul_precision('high')


# ==========================================
# 1. 定义模型结构 (迁移学习：强制使用 5d 的架构)
# ==========================================
class StockCNN5d(nn.Module):
    def __init__(self):
        super(StockCNN5d, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.01), nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(64, 128, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.01), nn.MaxPool2d(kernel_size=(2, 1))
        )
        # 降采样后的图像尺寸与 5d 相同，全连接层维度保持 15360
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(15360, 2))

    def forward(self, x):
        x = self.net(x)
        return self.fc(x.view(x.size(0), -1))


# ==========================================
# 2. 流式推理主引擎
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 正在使用极速推理设备: {device} (RTX 5090 模式就绪)")

    NPY_DIR = './us_transfer_images'
    START_DATE = '2020-01-01'

    # 注意：这里依然加载之前训练好的 A 股 5d 模型，这是迁移学习的核心！
    MODEL_PATHS = [f'stock_cnn_5d_run{i}.pth' for i in range(1, 6)]

    # A. 一次性把 5 个 A 股模型全部预加载到显存
    models = []
    for path in MODEL_PATHS:
        if os.path.exists(path):
            print(f"正在预加载 A 股 5d 权重: {path}")
            model = StockCNN5d().to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            models.append(model)

    if len(models) == 0:
        raise ValueError("未找到任何 A 股 5d 预训练模型权重！")

    # B. 遍历迁移学习的两个特征池
    for config in ['20d_to_5d', '60d_to_5d']:
        print(f"\n{'=' * 40}\n🚀 启动美股尺度迁移测试: {config}\n{'=' * 40}")
        target_dir = os.path.join(NPY_DIR, config)

        if not os.path.exists(target_dir):
            print(f"⚠️ 未找到特征目录 {target_dir}，请先运行数据生成脚本。跳过...")
            continue

        files = [f for f in os.listdir(target_dir) if f.endswith('_X.npy')]
        print(f"📦 成功扫描到 {len(files)} 只美股的降采样矩阵，开始流式推理...")

        res_dates, res_codes, res_probs = [], [], []

        # C. 逐只股票读取，内存消耗恒定
        with torch.no_grad():
            for f in tqdm(files, desc=f"Transfer Predicting ({config})"):
                code = f.replace('_X.npy', '')
                try:
                    imgs = np.load(os.path.join(target_dir, f))
                    dates = np.load(os.path.join(target_dir, f"{code}_dates.npy"), allow_pickle=True)
                except Exception:
                    continue

                # 严格过滤日期
                mask = (dates >= START_DATE) & (dates <= '2024-12-31')
                if not np.any(mask): continue

                sub_imgs = imgs[mask]
                sub_dates = dates[mask]

                # 转 Tensor (N, 1, H, W)
                tensor_imgs = torch.from_numpy(sub_imgs.astype(np.float32) / 255.0).unsqueeze(1).to(device)

                # D. 在显存内直接过 5 个模型并求平均
                stock_probs_sum = np.zeros(len(sub_dates))
                for model in models:
                    outputs = model(tensor_imgs)
                    prob = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                    stock_probs_sum += prob

                stock_final_probs = stock_probs_sum / len(models)

                # 收集结果
                res_dates.extend(sub_dates)
                res_codes.extend([code] * len(sub_dates))
                res_probs.extend(stock_final_probs)

        # E. 保存该配置的预测结果
        out_name = f'cnn_transfer_predictions_US_{config}.csv'
        df_results = pd.DataFrame({'date': res_dates, 'code': res_codes, 'prob': res_probs})
        df_results = df_results.sort_values(['date', 'code'])
        df_results.to_csv(out_name, index=False)
        print(f"✅ 美股 {config} 预测完成！共 {len(df_results)} 个预测点，结果已存入 {out_name}")