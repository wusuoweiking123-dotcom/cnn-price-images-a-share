import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

# 开启 CuDNN 底层算法自动优化
torch.backends.cudnn.benchmark = True
# 开启 TensorCore 加速 (针对 Ada Lovelace / Blackwell 架构的极致优化)
torch.set_float32_matmul_precision('high')


class StockCNN5d(nn.Module):
    def __init__(self):
        super(StockCNN5d, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.01), nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(64, 128, kernel_size=(5, 3), padding=(2, 1)),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.01), nn.MaxPool2d(kernel_size=(2, 1))
        )
        self.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(128 * 8 * 15, 2))

    def forward(self, x):
        x = self.net(x)
        return self.fc(x.view(x.size(0), -1))


class TransferDataset(Dataset):
    def __init__(self, npy_dir, config_name='20d_to_5d'):
        sub_dir = os.path.join(npy_dir, config_name)
        if not os.path.exists(sub_dir):
            raise FileNotFoundError(f"未找到: {sub_dir}")

        files = [f for f in os.listdir(sub_dir) if f.endswith('_X.npy')]

        all_imgs, all_dates, all_codes = [], [], []
        for f in tqdm(files, desc=f"Loading {config_name} matrices"):
            code = f.replace('_X.npy', '')
            imgs = np.load(os.path.join(sub_dir, f), mmap_mode='r')
            dates = np.load(os.path.join(sub_dir, f"{code}_dates.npy"), mmap_mode='r', allow_pickle=True)

            all_imgs.append(imgs)
            all_dates.append(dates)
            all_codes.extend([code] * len(dates))

        self.images = np.concatenate(all_imgs, axis=0)
        self.dates = np.concatenate(all_dates, axis=0)
        self.codes = np.array(all_codes)

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, idx):
        img = torch.from_numpy(self.images[idx].astype(np.float32) / 255.0).unsqueeze(0)
        return img, self.dates[idx], self.codes[idx]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"💻 正在使用极速推理设备: {device} (RTX 5090 模式就绪)")

    NPY_DIR = './transfer_images'
    MODEL_PATHS = [f'stock_cnn_5d_run{i}.pth' for i in range(1, 6)]

    for config in ['20d_to_5d', '60d_to_5d']:
        print(f"\n{'=' * 40}\n🚀 启动迁移测试: {config}\n{'=' * 40}")

        test_dataset = TransferDataset(npy_dir=NPY_DIR, config_name=config)

        # 5090 专属吞吐管道优化
        # Batch Size 直接拉到 16384 (因为32x15单通道图像在显存里如微尘一般)
        test_loader = DataLoader(
            test_dataset,
            batch_size=16384,
            shuffle=False,
            num_workers=16,
            pin_memory=True,
            prefetch_factor=4,  # 提前预取批次，不让 GPU 处于等待状态
            persistent_workers=True  # 保持 Worker 进程，避免换模型时的进程销毁重建开销
        )

        all_probs_sum = None
        all_dates, all_codes = [], []
        valid_model_count = 0

        for path in MODEL_PATHS:
            if not os.path.exists(path): continue
            valid_model_count += 1

            model = StockCNN5d().to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()

            # PyTorch 2.0+ 终极加速：图算子融合
            try:
                model = torch.compile(model)
            except Exception as e:
                print(f"未能启用 torch.compile ({e})，将使用原生模式运行。")

            current_run_probs = []

            # 使用 inference_mode 替代 no_grad，底层禁用所有 autograd 追踪机制，比 no_grad 更快
            with torch.inference_mode():
                for imgs, dates, codes in tqdm(test_loader, desc=f"Inference Run {valid_model_count}"):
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

        if valid_model_count > 0:
            final_probs = all_probs_sum / valid_model_count
            df_results = pd.DataFrame({'date': all_dates, 'code': all_codes, 'prob': final_probs})
            df_results = df_results.sort_values(['date', 'code'])

            out_name = f'cnn_transfer_predictions_{config}.csv'
            df_results.to_csv(out_name, index=False)
            print(f"✅ {config} 预测完成！结果已存入 {out_name}")