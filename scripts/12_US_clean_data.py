import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

def format_us_single_stock(file_path, output_dir):
    """
    清洗美股数据：规范化列名、处理CRSP负数价格、衍生市值/成交额、剔除上市不满12个月的
    """
    file_name = os.path.basename(file_path)
    try:
        # 读取美股原始数据
        df = pd.read_csv(file_path, low_memory=False)

        if df.empty or len(df) < 20:
            return False, file_name, "数据过少或为空"

        # 1. 检查是否存在必要的 CRSP 列
        # PERMNO(代码), date(日期), PRC(收盘), OPENPRC(开盘), ASKHI(最高), BIDLO(最低), VOL(成交量), SHROUT(流通股本)
        required_crsp_cols = ['PERMNO', 'date', 'PRC', 'OPENPRC', 'ASKHI', 'BIDLO', 'VOL']
        if not all(col in df.columns for col in required_crsp_cols):
             return False, file_name, "缺少 CRSP 核心列"

        # 2. 转换日期并计算生存时间（剔除上市未满12个月）
        df['date'] = pd.to_datetime(df['date'])
        listing_duration = (df['date'].max() - df['date'].min()).days
        if listing_duration < 365:
            return False, file_name, f"上市未满12个月 (仅 {listing_duration} 天)"

        # 3. 字段映射重命名
        rename_map = {
            'PERMNO': 'code',
            'ASKHI': 'high',
            'BIDLO': 'low',
            'OPENPRC': 'open',
            'PRC': 'close',
            'VOL': 'volume'
        }
        df = df.rename(columns=rename_map)

        # 4. CRSP 特有“排雷”：把无成交时的负数价格全部转为正数
        price_cols = ['high', 'low', 'open', 'close']
        for col in price_cols:
            df[col] = df[col].abs()

        # 对于缺失的价格，使用前向填充保持连续性
        df[price_cols] = df[price_cols].ffill()

        # 5. 衍生 A 股有的字段：amount (成交额) 和 market_cap (市值)
        # 成交额 = 成交量 * 收盘价
        df['amount'] = df['volume'] * df['close']

        # 市值 = 收盘价 * 发行股数 (CRSP中 SHROUT 通常以千股为单位)
        if 'SHROUT' in df.columns:
            df['market_cap'] = df['close'] * df['SHROUT']
        else:
            df['market_cap'] = np.nan

        # 6. 截取目标列并按严格顺序排列
        target_columns = [
            'code', 'date', 'high', 'low', 'open',
            'close', 'volume', 'amount', 'market_cap'
        ]

        df_cleaned = df[target_columns].copy()

        # 将日期转回标准字符串 YYYY-MM-DD
        df_cleaned['date'] = df_cleaned['date'].dt.strftime('%Y-%m-%d')

        # 7. 导出到最终文件夹
        output_path = os.path.join(output_dir, file_name)
        df_cleaned.to_csv(output_path, index=False)

        return True, file_name, "转换清洗成功"

    except Exception as e:
        return False, file_name, f"处理失败: {str(e)}"


if __name__ == '__main__':
    # 你之前拆分出来的、未清洗的美股单个 CSV 文件夹
    SOURCE_DIR = 'US_Stocks_Individual_CSV'

    # 完全对齐 A 股格式的美股最终文件夹
    OUTPUT_DIR = 'Standardized_US_Share_Data'

    # 获取所有待处理文件
    if not os.path.exists(SOURCE_DIR):
         print(f"找不到文件夹 '{SOURCE_DIR}'，请确保你已经拆分好了美股数据！")
         exit()

    csv_files = [os.path.join(SOURCE_DIR, f) for f in os.listdir(SOURCE_DIR) if f.endswith('.csv')]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"🇺🇸 准备标准化清洗 {len(csv_files)} 只美股数据...")

    # 启动多进程
    max_workers = max(1, os.cpu_count() - 2)
    print(f"🚀 启动多进程，分配核心数: {max_workers}")

    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(format_us_single_stock, path, OUTPUT_DIR) for path in csv_files]

        for future in tqdm(futures, total=len(futures), desc="美股格式统一转换中"):
            results.append(future.result())

    # 统计战报
    success_count = sum(1 for r in results if r[0])
    short_listing_count = sum(1 for r in results if not r[0] and "未满12个月" in r[2])
    error_count = len(results) - success_count - short_listing_count

    print("\n" + "="*40)
    print("✨ 美股标准化转换完成！战报如下：")
    print("="*40)
    print(f"✅ 成功转换保留 : {success_count} 只股票")
    print(f"🗑️ 剔除次新股   : {short_listing_count} 只 (上市不满一年)")
    print(f"❌ 缺少关键字段/报错 : {error_count} 只")
    print(f"\n📂 完全对齐 A 股格式的美股数据已存入: '{OUTPUT_DIR}' 文件夹。")