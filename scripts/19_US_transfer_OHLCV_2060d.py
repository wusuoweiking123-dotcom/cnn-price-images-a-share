import pandas as pd
import numpy as np
import os
import cv2
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

cv2.setNumThreads(0)

class TransferImageGenerator:
    # 修改点 1：默认结束日期改为 2024-12-31
    def __init__(self, df, save_dir='us_transfer_images', target_start_date='2020-01-01', target_end_date='2024-12-31'):
        self.df = df.copy()
        self.save_dir = save_dir
        self.target_start_date = pd.to_datetime(target_start_date)
        self.target_end_date = pd.to_datetime(target_end_date)

        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df = self.df.sort_values('date').reset_index(drop=True)
        self.df['future_5d_ret'] = self.df['close'].shift(-5) / self.df['close'] - 1

        self.transfer_configs = {
            '20d_to_5d': {'total_days': 20, 'chunk_size': 4},
            '60d_to_5d': {'total_days': 60, 'chunk_size': 12}
        }

        for config_name in self.transfer_configs.keys():
            os.makedirs(os.path.join(save_dir, config_name), exist_ok=True)

    def _render_image_vectorized(self, window_df, height=32, W=5):
        p0 = window_df['close'].iloc[0]
        if pd.isna(p0) or p0 <= 0: return None

        rets = window_df['ret'].values
        rel_path = np.cumprod(1 + rets)
        if rel_path[0] == 0: rel_path[0] = 1e-5
        rel_path = rel_path / rel_path[0]

        safe_close = window_df['close'].replace(0, np.nan).ffill().fillna(1.0).values
        scale_factor = rel_path / safe_close
        scale_factor = np.clip(scale_factor, 0, 1000)

        sma_norm = window_df['sma_5'].values * scale_factor

        all_p = np.concatenate([window_df['open'].values * scale_factor,
                                window_df['high'].values * scale_factor,
                                window_df['low'].values * scale_factor,
                                rel_path, sma_norm])

        all_p = np.nan_to_num(all_p, nan=np.nan, posinf=np.nan, neginf=np.nan)
        if np.isnan(all_p).all(): return None

        p_max, p_min = np.nanmax(all_p), np.nanmin(all_p)
        if p_max == p_min or np.isnan(p_max): return None

        ohlc_h_limit = int(height * 0.8)

        def to_y(val):
            val = np.asarray(val, dtype=float)
            y_float = (ohlc_h_limit - 1) - (val - p_min) / (p_max - p_min) * (ohlc_h_limit - 1)
            y_safe = np.nan_to_num(y_float, nan=-1.0, posinf=-1.0, neginf=-1.0)
            return np.round(y_safe).astype(int)

        y_o = to_y(window_df['open'].values * scale_factor)
        y_h = to_y(window_df['high'].values * scale_factor)
        y_l = to_y(window_df['low'].values * scale_factor)
        y_c_raw = to_y(rel_path)
        y_c = np.where(np.isnan(window_df['close'].values), -1, y_c_raw)
        y_sma = to_y(sma_norm)

        img = np.zeros((height, W * 3), dtype=np.uint8)
        sma_points = []

        for i in range(W):
            x_mid = i * 3 + 1
            if y_h[i] >= 0 and y_l[i] >= 0: img[y_h[i]: y_l[i] + 1, x_mid] = 255
            if y_o[i] >= 0: img[y_o[i], i * 3] = 255
            if y_c[i] >= 0: img[y_c[i], i * 3 + 2] = 255
            if y_sma[i] >= 0: sma_points.append((x_mid, y_sma[i]))

        if len(sma_points) > 1:
            for j in range(len(sma_points) - 1):
                cv2.line(img, sma_points[j], sma_points[j + 1], 255, 1)

        vol_h_limit = int(height * 0.2)
        v_raw = window_df['volume'].values
        v_raw_safe = np.nan_to_num(v_raw, nan=0.0, posinf=0.0, neginf=0.0)
        v_max = np.max(v_raw_safe)

        if v_max > 0:
            v_px_h = np.round((v_raw_safe / v_max) * vol_h_limit).astype(int)
            for i in range(W):
                if v_px_h[i] > 0:
                    img[height - v_px_h[i]: height, i * 3 + 1] = 255
        return img

    def _downsample_chunk(self, raw_window, chunk_size):
        chunks = [raw_window.iloc[i:i + chunk_size] for i in range(0, len(raw_window), chunk_size)]
        if len(chunks) != 5: return None

        meta_bars = []
        for chunk in chunks:
            if chunk.empty: return None
            meta_bars.append({
                'open': chunk['open'].iloc[0],
                'high': chunk['high'].max(),
                'low': chunk['low'].min(),
                'close': chunk['close'].iloc[-1],
                'volume': chunk['volume'].sum()
            })

        meta_df = pd.DataFrame(meta_bars)
        meta_df['ret'] = meta_df['close'].pct_change().fillna(0)
        meta_df['sma_5'] = meta_df['close'].rolling(window=5, min_periods=1).mean()
        return meta_df

    def generate_images(self):
        # 修改点 2：去除了 A 股代码补齐逻辑，直接使用美股代码
        stock_code = str(self.df['code'].iloc[0])

        friday_indices = self.df[
            (self.df['date'].dt.dayofweek == 4) &
            (self.df['date'] >= self.target_start_date) &
            (self.df['date'] <= self.target_end_date)
            ].index

        storage = {cfg: {'images': [], 'labels': [], 'dates': []} for cfg in self.transfer_configs.keys()}

        for idx in friday_indices:
            label_val = self.df.loc[idx, 'future_5d_ret']
            if pd.isna(label_val): continue
            label = 1 if label_val > 0 else 0
            date_str = self.df.loc[idx, 'date'].strftime('%Y-%m-%d')

            for config_name, params in self.transfer_configs.items():
                total_days = params['total_days']
                chunk_size = params['chunk_size']

                if idx - total_days + 1 < 0: continue
                raw_window = self.df.iloc[idx - total_days + 1: idx + 1]

                meta_df = self._downsample_chunk(raw_window, chunk_size)
                if meta_df is None: continue

                img_matrix = self._render_image_vectorized(meta_df, height=32, W=5)

                if img_matrix is not None:
                    storage[config_name]['images'].append(img_matrix)
                    storage[config_name]['labels'].append(label)
                    storage[config_name]['dates'].append(date_str)

        for config_name in self.transfer_configs.keys():
            if len(storage[config_name]['images']) > 0:
                sub_dir = os.path.join(self.save_dir, config_name)
                np.save(os.path.join(sub_dir, f"{stock_code}_X.npy"),
                        np.array(storage[config_name]['images'], dtype=np.uint8))
                np.save(os.path.join(sub_dir, f"{stock_code}_y.npy"),
                        np.array(storage[config_name]['labels'], dtype=np.int64))
                np.save(os.path.join(sub_dir, f"{stock_code}_dates.npy"), np.array(storage[config_name]['dates']))


def process_single_stock(file_path, save_dir, start_date, end_date):
    try:
        df = pd.read_csv(file_path)
        if df.empty: return
        gen = TransferImageGenerator(df, save_dir=save_dir, target_start_date=start_date, target_end_date=end_date)
        gen.generate_images()
    except Exception as e:
        pass


if __name__ == '__main__':
    # 修改点 3：输入路径改为美股数据，输出路径设为专属的美股 transfer 文件夹
    source_dir = 'Standardized_US_Share_Data'
    output_dir = 'us_transfer_images'
    csv_files = [os.path.join(source_dir, f) for f in os.listdir(source_dir) if f.endswith('.csv')]

    os.makedirs(output_dir, exist_ok=True)
    # CPU火力全开：不再保留核心，压榨所有算力
    max_workers = max(1, os.cpu_count() - 2)

    print(f"🚀 启动美股尺度迁移图像生成... 满载 CPU 核心数: {max_workers}")
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 修改点 4：结束日期改为 2024-12-31
        futures = [executor.submit(process_single_stock, fp, output_dir, '2020-01-01', '2024-12-31') for fp in
                   csv_files]
        for future in tqdm(futures, total=len(futures), desc="Processing US Stocks"):
            future.result()