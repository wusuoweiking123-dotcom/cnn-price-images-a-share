# %% [markdown]
# ### 数据要求
# 
# ##### 所有可通过 AKshare 获取的中国A股普通股（上海和深圳证券交易所）。
# ##### 排除上市交易时间少于12个月的股票。
# ##### 这里暂时还是用akshare下载的股票代码
# %%
import akshare as ak
import pandas as pd
stock_info_df = ak.stock_info_a_code_name()
print(f"获取到 {len(stock_info_df)} 只股票")


# 核心逻辑：通过首字母过滤，只保留上交所和深交所股票，剔除北交所等
stock_info_df = stock_info_df[stock_info_df['code'].str.startswith(('0', '3', '6'))].reset_index(drop=True)

print(f"过滤后获取到沪深A股共 {len(stock_info_df)} 只")

# 保存到本地文件
stock_info_df.to_csv('a_share_stock_list.csv', index=False, encoding='utf-8-sig')
df1 = pd.read_csv('a_share_stock_list.csv')
print("\n前5只股票示例：")
print(df1.head(5))
# %% [markdown]
# ### 下载 2014.06.01 至 2025.12.31 的历史数据 确保画出完整SMA
# 
# ####  样本期间
# 
# ##### 训练/验证期：2015年1月1日 至 2019年12月31日（5年）
# ##### 样本外（测试期）：2020年1月1日 至 2025年12月31日（6年）
# ##### 重要提示：最终的表现结论必须基于 2020–2025 年的样本外结果。
# ##### 为确保SMA 还需下载2014年数据
# 
# ####  变量（日度）
# 
# ##### open价 (Open), high价 (High), low价 (Low), close价 (Close) volume (Volume), 成交金额 (Amount)
# ##### 在数据收集阶段，将每只股票的数据单独存储。
# %%
import pandas as pd
df1 = pd.read_csv("a_share_stock_list.csv", dtype={'code': str})
df1.head()
print(len(df1))
# %% [markdown]
# #### 这里用baostock下载股票数据
# %%
import baostock as bs
import pandas as pd
import numpy as np # 新增 numpy 用于处理除零错误
import os
from tqdm import tqdm

# 🚀 必须换一个全新的文件夹名，防止读取到没有市值字段的旧文件导致断点续传直接跳过！
SAVE_DIR = "2014-2025data_baostock_with_cap"
os.makedirs(SAVE_DIR, exist_ok=True)

# 1. 登录系统
lg = bs.login()
if lg.error_code != '0':
    print(f"登录失败: {lg.error_msg}")

# 2. 读取股票列表 (确保 code 是 6 位字符串)
df_list = pd.read_csv("a_share_stock_list.csv", dtype={'code': str})

# 3. 转换代码格式：BaoStock 要求 sh.600000 或 sz.000001
def format_code(code):
    if code.startswith('6'):
        return f"sh.{code}"
    else:
        return f"sz.{code}"

symbols = df_list['code'].apply(format_code).tolist()

print(f"准备下载 {len(symbols)} 只股票数据...")

# 4. 循环下载
for full_code in tqdm(symbols):
    pure_code = full_code.split('.')[1]
    file_path = os.path.join(SAVE_DIR, f"{pure_code}.csv")

    # 断点续传逻辑：如果全新文件夹里有下到一半的，才会跳过
    if os.path.exists(file_path):
        continue

    # 查询 K 线数据 (加入 turn)
    rs = bs.query_history_k_data_plus(
        full_code,
        "date,code,open,high,low,close,volume,amount,adjustflag,turn",
        start_date='2014-06-01',
        end_date='2025-12-31',
        frequency="d",
        adjustflag="2"  # 2 表示前复权
    )

    if rs.error_code == '0':
        data_list = []
        while (rs.error_code == '0') & rs.next():
            data_list.append(rs.get_row_data())

        if data_list:
            df = pd.DataFrame(data_list, columns=rs.fields)

            # 将数据转换为数值型，防止字符串报错
            df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
            df['turn'] = pd.to_numeric(df['turn'], errors='coerce')

            # 计算流通市值 (Circulating Market Cap)
            df['market_cap'] = np.where(
                (df['turn'].notna()) & (df['turn'] > 0),
                df['amount'] * 100 / df['turn'],
                np.nan
            )

            df.to_csv(file_path, index=False)
    else:
        print(f" {full_code} 获取失败: {rs.error_msg}")

# 5. 登出系统 (帮你把这里的代码补全了)
bs.logout()
print("全部任务完成！新数据已保存在: ", SAVE_DIR)
# %% [markdown]
# #### 这里用pandas筛除未满12月的
# %%
import pandas as pd
import os
from tqdm import tqdm
import shutil

src_dir = "2014-2025data_baostock_with_cap"
dst_dir = src_dir + "_good"
stock_list_file = "a_share_stock_list.csv"

os.makedirs(dst_dir, exist_ok=True)

stock_list = pd.read_csv(stock_list_file, dtype={'code': str})

good_codes = []

print("正在筛选交易数据满 12 个月的股票...")
for fn in tqdm(os.listdir(src_dir)):
    if not fn.endswith(".csv"):
        continue

    code = fn.replace('.csv', '')
    path = os.path.join(src_dir, fn)

    try:
        df = pd.read_csv(path, parse_dates=['date'])

        if df.empty:
            continue
        months = df['date'].dt.to_period('M').nunique()

        if months >= 12:
            good_codes.append(code)
            shutil.copy(path, os.path.join(dst_dir, fn))

    except Exception as e:
        print(f"处理文件 {fn} 时出错: {e}")
        continue

print(f"找到 {len(good_codes)} 支满 12 个月数据的股票")

good_stocks = stock_list[stock_list['code'].isin(good_codes)]

good_stocks.to_csv(f"{dst_dir}/good_stocks_list.csv", index=False, encoding='utf-8-sig')
pd.Series(good_codes, name='code').to_csv(f"{dst_dir}/good_codes.csv", index=False)

print("\n结果统计：")
print(f"原始股票总数：{len(stock_list)} 只")
print(f"最终保留股票：{len(good_stocks)} 只")
print(f"\n结果已保存至：{dst_dir}")
print("\n前5只符合条件的股票：")
print(good_stocks.head(5).to_string(index=False))