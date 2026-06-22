import pandas as pd
import numpy as np
import os
import cv2
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

cv2.setNumThreads(0)


class StockImageGenerator:
    def __init__(self, df, window_sizes=[5, 20, 60], save_dir='stock_images', target_start_date='2015-01-01',
                 target_end_date='2025-12-31'):
        self.df = df.copy()
        self.window_sizes = window_sizes
        self.save_dir = save_dir

        self.target_start_date = pd.to_datetime(target_start_date)
        self.target_end_date = pd.to_datetime(target_end_date)

        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df = self.df.sort_values('date').reset_index(drop=True)

        self.df['future_5d_ret'] = self.df['close'].shift(-5) / self.df['close'] - 1

        if 'ret' not in self.df.columns:
            self.df['ret'] = self.df['close'].pct_change().fillna(0)

        self.df['ret'] = np.nan_to_num(self.df['ret'], nan=0.0, posinf=0.0, neginf=0.0)

        for W in self.window_sizes:
            self.df[f'sma_{W}'] = self.df['close'].rolling(window=W).mean()
            os.makedirs(os.path.join(save_dir, f'{W}d'), exist_ok=True)

    def _render_image_vectorized(self, window_df, W, height):
        p0 = window_df['close'].iloc[0]
        if pd.isna(p0) or p0 <= 0: return None

        rets = window_df['ret'].values
        rel_path = np.cumprod(1 + rets)

        if rel_path[0] == 0:
            rel_path[0] = 1e-5
        rel_path = rel_path / rel_path[0]

        safe_close = window_df['close'].replace(0, np.nan).ffill().fillna(1.0).values
        scale_factor = rel_path / safe_close
        scale_factor = np.clip(scale_factor, 0, 1000) #！！！！！！！！！

        sma_norm = window_df[f'sma_{W}'].values * scale_factor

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

            if y_h[i] >= 0 and y_l[i] >= 0:
                img[y_h[i]: y_l[i] + 1, x_mid] = 255

            if y_o[i] >= 0:
                img[y_o[i], i * 3] = 255

            if y_c[i] >= 0:
                img[y_c[i], i * 3 + 2] = 255

            if y_sma[i] >= 0:
                sma_points.append((x_mid, y_sma[i]))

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

    def generate_images(self):
        raw_code = str(self.df['code'].iloc[0])
        if '.' in raw_code:
            stock_code = raw_code.split('.')[1]
        else:
            stock_code = raw_code.zfill(6)

        friday_indices = self.df[
            (self.df['date'].dt.dayofweek == 4) &
            (self.df['date'] >= self.target_start_date) &
            (self.df['date'] <= self.target_end_date)
            ].index

        storage = {W: {'images': [], 'labels': [], 'dates': []} for W in self.window_sizes}

        for idx in friday_indices:
            label_val = self.df.loc[idx, 'future_5d_ret']
            if pd.isna(label_val): continue

            label = 1 if label_val > 0 else 0
            date_str = self.df.loc[idx, 'date'].strftime('%Y-%m-%d')

            for W in self.window_sizes:
                if idx - W + 1 < 0: continue

                window_data = self.df.iloc[idx - W + 1: idx + 1]

                if window_data[f'sma_{W}'].isna().any():
                    continue

                h = {5: 32, 20: 64, 60: 96}.get(W, 32)

                img_matrix = self._render_image_vectorized(window_data, W, h)

                if img_matrix is not None:
                    storage[W]['images'].append(img_matrix)
                    storage[W]['labels'].append(label)
                    storage[W]['dates'].append(date_str)

        for W in self.window_sizes:
            if len(storage[W]['images']) > 0:
                sub_dir = os.path.join(self.save_dir, f'{W}d')

                np.save(os.path.join(sub_dir, f"{stock_code}_X.npy"), np.array(storage[W]['images'], dtype=np.uint8))
                np.save(os.path.join(sub_dir, f"{stock_code}_y.npy"), np.array(storage[W]['labels'], dtype=np.int64))
                np.save(os.path.join(sub_dir, f"{stock_code}_dates.npy"), np.array(storage[W]['dates']))
        print(f"Stock {stock_code} successfully.")


def process_single_stock(file_path, save_dir, start_date, end_date):
    try:
        stock_code = os.path.basename(file_path).replace('.csv', '')
        check_file = os.path.join(save_dir, '60d', f"{stock_code}_X.npy")
        if os.path.exists(check_file):
            return


        df = pd.read_csv(file_path)
        if df.empty:
            return

        gen = StockImageGenerator(
            df,
            window_sizes=[5, 20, 60],
            save_dir=save_dir,
            target_start_date=start_date,
            target_end_date=end_date
        )
        gen.generate_images()
    except Exception as e:
        print(f"\n[Error] Failed to process {file_path}: {e}")



if __name__ == '__main__':
    source_dir = '2014-2025data_baostock_with_cap_good'
    output_dir = 'stock_images'

    csv_files = [os.path.join(source_dir, f) for f in os.listdir(source_dir) if f.endswith('.csv')]

    print(f"总共找到 {len(csv_files)} 个股票数据文件，准备开始批量生成图像特征...")

    os.makedirs(output_dir, exist_ok=True)
    for W in [5, 20, 60]:
        os.makedirs(os.path.join(output_dir, f'{W}d'), exist_ok=True)

    max_workers = max(1, os.cpu_count() - 2)
    print(f"🚀 启动多进程加速，分配的 CPU 核心数: {max_workers}")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for file_path in csv_files:
            futures.append(
                executor.submit(
                    process_single_stock,
                    file_path,
                    output_dir,
                    '2015-01-01',
                    '2025-12-31'
                )
            )

        for future in tqdm(futures, total=len(futures), desc="Processing All Stocks"):
            future.result()

    print(f"\n完成！所有 Numpy 矩阵已保存在 '{output_dir}' 文件夹中。")
