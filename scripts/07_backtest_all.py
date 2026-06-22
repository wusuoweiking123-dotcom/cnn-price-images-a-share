# %% [markdown]
# ### 终极量化回测流水线：严格数据清洗 + 周频截面调仓 + 多维度IC评估 + 严格10分组
# %%
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ================= 1. 核心流水线配置 =================
CSV_DIR = './2014-2025data_baostock_with_cap_good'  # 底层股票数据文件夹
TRANSACTION_COST = 0.0001  # 交易成本 (万分之一)

# 核心控制变量
ANN_FACTOR = 52  # 周频调仓，每年 52 次
WINDOWS = ['5d', '20d', '60d']  # 需要遍历的预测特征窗口

# 需要计算 IC 的策略信号列 (包含模型预测概率与传统因子)
SIGNALS = ['prob', 'MOM_signal', 'STR_signal', 'WSTR_signal', 'TREND_signal']


# ================= 2. 底层数据清洗与加载模块 =================
def get_cleaned_paper_data(csv_dir, df_pred):
    all_rets = []
    raw_codes = df_pred['code'].unique()
    codes_series = pd.Series(raw_codes).astype(str)

    # 统一代码格式化 (sh. / sz.)
    is_numeric = ~codes_series.str.startswith(('sh.', 'sz.'))
    fmt_codes_series = codes_series.copy()
    if is_numeric.any():
        padded_codes = fmt_codes_series[is_numeric].str.zfill(6)
        fmt_codes_series[is_numeric] = np.where(
            padded_codes.str.startswith('6'), 'sh.' + padded_codes, 'sz.' + padded_codes
        )

    code_map = dict(zip(raw_codes, fmt_codes_series))

    for raw_code, fmt_code in tqdm(code_map.items(), desc=f"Cleaning & Loading Data"):
        file_path = os.path.join(csv_dir, f"{fmt_code}.csv")
        if not os.path.exists(file_path):
            fallback_code = str(raw_code).zfill(6)
            file_path2 = os.path.join(csv_dir, f"{fallback_code}.csv")
            if os.path.exists(file_path2):
                file_path = file_path2
            else:
                continue

        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()

        # 检查必需的基础列 (增加了 high 和 volume 用于清洗)
        if not {'date', 'close', 'high', 'open', 'volume', 'market_cap'}.issubset(df.columns):
            continue

        # --- 核心清洗闸门 ---
        # 1. 基础清理：剔除停牌和无效数据
        df = df.dropna(subset=['close', 'date', 'volume'])
        df = df[(df['volume'] > 0) & (df['close'] > 0.01)]

        # 2. 剔除涨停板 (防止买入不可交易的股票)
        df['prev_close'] = df['close'].shift(1)
        # 宽泛涨停定义：收盘涨幅超9.8%且收盘价等于最高价
        df['is_limit_up'] = (df['close'] >= df['prev_close'] * 1.098) & (df['close'] == df['high'])
        df = df[df['is_limit_up'] == False]

        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

        # 3. 计算传统因子 (使用 replace 防止除0)
        df['WSTR_signal'] = -(df['close'] / df['close'].shift(5).replace(0, np.nan) - 1)
        df['STR_signal'] = -(df['close'] / df['close'].shift(21).replace(0, np.nan) - 1)
        df['MOM_signal'] = df['close'].shift(21) / df['close'].shift(252).replace(0, np.nan) - 1
        ma_20 = df['close'].rolling(20).mean()
        ma_60 = df['close'].rolling(60).mean()
        ma_120 = df['close'].rolling(120).mean()
        df['TREND_signal'] = (df['close'] / ma_20 + df['close'] / ma_60 + df['close'] / ma_120) / 3 - 1

        df['daily_ret'] = df['close'].pct_change()
        df['Volatility'] = df['daily_ret'].rolling(window=20).std()
        df['Size'] = np.log(df['market_cap'].replace(0, np.nan) + 1e-8)

        temp = df[['date', 'close', 'market_cap', 'WSTR_signal', 'STR_signal', 'MOM_signal', 'TREND_signal',
                   'Volatility', 'Size']].copy()
        temp['code'] = raw_code
        all_rets.append(temp.dropna())

    return pd.concat(all_rets, ignore_index=True)


# ================= 3. IC与收益率计算模块 =================
def evaluate_ic_metrics(df_base):
    daily_ic_list = []

    for date, group in df_base.groupby('date'):
        if len(group) < 30:  # 样本太少不计入
            continue

        available_sigs = [sig for sig in SIGNALS if sig in group.columns]
        # 计算 Rank IC (Spearman秩相关系数)
        corr_matrix = group[available_sigs + ['real_next_ret']].corr(method='spearman')

        ic_dict = {'date': date}
        for sig in available_sigs:
            ic_dict[f'{sig}_IC'] = corr_matrix.loc[sig, 'real_next_ret']
        daily_ic_list.append(ic_dict)

    daily_ic_df = pd.DataFrame(daily_ic_list).set_index('date')

    print(f"\n{'-' * 20} IC Evaluation {'-' * 20}")
    print(f"{'Strategy':<14} | {'Rank IC':<8} | {'IC Std':<8} | {'ICIR':<8} | {'Win Rate'}")
    for sig in SIGNALS:
        col = f'{sig}_IC'
        if col in daily_ic_df.columns:
            mean_ic = daily_ic_df[col].mean()
            std_ic = daily_ic_df[col].std()
            icir = mean_ic / std_ic if std_ic != 0 else 0
            win_rate = (daily_ic_df[col] > 0).mean()
            print(f"{sig:<14} | {mean_ic:>8.4f} | {std_ic:>8.4f} | {icir:>8.4f} | {win_rate:>8.4f}")

    return daily_ic_df


def calc_turnover_and_net_return(df_group, cost_rate):
    df_group['weight'] = 1.0 / df_group.groupby('date')['code'].transform('count')
    w_t = df_group.pivot(index='date', columns='code', values='weight').fillna(0)
    r_t = df_group.pivot(index='date', columns='code', values='real_next_ret').fillna(0)

    port_raw_ret = (w_t * r_t).sum(axis=1)
    w_drift = w_t * (1 + r_t)
    w_drift = w_drift.div(w_drift.sum(axis=1), axis=0).fillna(0)
    w_next = w_t.shift(-1).fillna(0)

    turnover = (w_next - w_drift).abs().sum(axis=1)
    t_cost = turnover * cost_rate
    port_net_ret = port_raw_ret - t_cost.shift(1).fillna(w_t.iloc[0].sum() * cost_rate)

    return port_raw_ret, port_net_ret, turnover


def eval_metrics(ret_series):
    mean_ret = ret_series.mean()
    std_ret = ret_series.std()
    ann_ret = mean_ret * ANN_FACTOR
    ann_vol = std_ret * np.sqrt(ANN_FACTOR)
    ann_sharpe = ann_ret / ann_vol if ann_vol != 0 else 0
    t_stat = mean_ret / (std_ret / np.sqrt(len(ret_series))) if std_ret != 0 else 0
    roll_max = (1 + ret_series).cumprod().cummax()
    max_dd = ((1 + ret_series).cumprod() / roll_max - 1.0).min()
    return ann_ret, ann_vol, ann_sharpe, max_dd, t_stat


# ================= 4. 严谨 10 分组回测引擎 =================
def run_decile_backtest(df_base, scenario_name, signal_col, top_n, apply_cost):
    current_cost_rate = TRANSACTION_COST if apply_cost else 0.0
    cost_status = "WITH COSTS" if apply_cost else "NO COSTS"

    df_bt = df_base.copy()
    if top_n is not None:
        df_bt = df_bt.groupby('date').apply(lambda x: x.nlargest(top_n, 'market_cap')).reset_index(drop=True)

    df_bt = df_bt.sort_values(['code', 'date']).reset_index(drop=True)

    # 严格的截面 10 分组逻辑 (废弃 Lazy)
    df_bt['pct_rank'] = df_bt.groupby('date')[signal_col].rank(pct=True, ascending=True)
    df_bt['decile'] = np.ceil(df_bt['pct_rank'] * 10).clip(1, 10).astype(int)

    port_rets_dict = {}
    turn_series = pd.Series(dtype=float)

    # 遍历 1 到 10 组
    for d in range(1, 11):
        df_d = df_bt[df_bt['decile'] == d].copy()
        if df_d.empty: continue
        raw_ret, net_ret, turn = calc_turnover_and_net_return(df_d, cost_rate=current_cost_rate)
        port_rets_dict[f'D{d}_Raw'] = raw_ret
        port_rets_dict[f'D{d}_Result'] = net_ret
        if d == 10: turn_series = turn

    ret_df = pd.DataFrame(port_rets_dict)

    # 计算 H-L 多空对冲收益 (第10组买入，第1组卖空)
    if 'D10_Raw' in ret_df.columns and 'D1_Raw' in ret_df.columns:
        ret_df['H-L_Raw'] = ret_df['D10_Raw'] - ret_df['D1_Raw']
        cost_d10 = ret_df['D10_Raw'] - ret_df['D10_Result']
        cost_d1 = ret_df['D1_Raw'] - ret_df['D1_Result']
        ret_df['H-L_Result'] = ret_df['H-L_Raw'] - (cost_d10 + cost_d1)
    else:
        ret_df['H-L_Result'] = 0

    if signal_col == 'prob':
        print(f"\n[{scenario_name} | {signal_col} | {cost_status}]")
        print(f"Avg Weekly Turnover (Top Decile): {turn_series.mean() if not turn_series.empty else 0:.4f}")
        print(f"{'Group':<12} | {'Ann Ret':<8} | {'Ann Vol':<8} | {'Sharpe':<8} | {'Max DD':<8} | {'t-stat'}")
        print("-" * 65)
        for col in ['D1_Result', 'D5_Result', 'D10_Result', 'H-L_Result']:
            if col in ret_df.columns:
                v = eval_metrics(ret_df[col])
                print(f"{col:<12} | {v[0]:>8.4f} | {v[1]:>8.4f} | {v[2]:>8.4f} | {v[3]:>8.4f} | {v[4]:>8.4f}")

    return ret_df


# ================= 5. 总引擎执行 =================
if __name__ == "__main__":
    plt.figure(figsize=(14, 8))
    colors = {'5d': 'red', '20d': 'blue', '60d': 'green'}

    for window in WINDOWS:
        print(f"\n{'=' * 20} INITIALIZING {window.upper()} PIPELINE {'=' * 20}")
        pred_path = f'cnn_{window}_predictions_2020_2025.csv'

        if not os.path.exists(pred_path):
            print(f"⚠️ Missing prediction file: {pred_path}. Skipping...")
            continue

        df_pred = pd.read_csv(pred_path)
        df_pred['date'] = pd.to_datetime(df_pred['date'])

        # 1. 获取清洗后的底表数据
        df_paper = get_cleaned_paper_data(CSV_DIR, df_pred)
        df_merged = pd.merge(df_pred, df_paper, on=['date', 'code'], how='inner')

        # 2. 严格周五截面逻辑构造真实收益率 (周频调仓)
        print("\n[Applying Strict Friday-to-Friday Rebalance Logic...]")
        df_friday = df_merged[df_merged['date'].dt.dayofweek == 4].copy()
        df_friday = df_friday.sort_values(['code', 'date'])
        df_friday['real_next_ret'] = df_friday.groupby('code')['close'].shift(-1) / df_friday['close'] - 1

        # 剔除无法计算收益及极度异常点
        df_friday = df_friday.dropna(subset=['real_next_ret'])
        df_friday = df_friday[df_friday['real_next_ret'].abs() < 0.80]

        # 3. 评估因子 IC 表现
        daily_ic_all = evaluate_ic_metrics(df_friday)

        # 4. 执行严谨 10 分组回测 (以 prob 即 CNN 预测结果为例画图)
        cnn_all_nocost = run_decile_backtest(df_friday, "All Stocks", 'prob', top_n=None, apply_cost=False)
        cnn_all_cost = run_decile_backtest(df_friday, "All Stocks", 'prob', top_n=None, apply_cost=True)
        cnn_t500_cost = run_decile_backtest(df_friday, "Top 500", 'prob', top_n=500, apply_cost=True)

        # 5. 统一绘制累积对冲收益图表 (H-L)
        if 'H-L_Result' in cnn_all_nocost.columns:
            plt.plot((1 + cnn_all_nocost['H-L_Result']).cumprod(),
                     label=f'CNN {window.upper()} H-L (All, No Cost)', color=colors[window], alpha=0.9)
            plt.plot((1 + cnn_all_cost['H-L_Result']).cumprod(),
                     label=f'CNN {window.upper()} H-L (All, Net Cost)', color=colors[window], linestyle='--', alpha=0.9)
            plt.plot((1 + cnn_t500_cost['H-L_Result']).cumprod(),
                     label=f'CNN {window.upper()} H-L (Top 500, Net Cost)', color=colors[window], linestyle=':',
                     alpha=0.7)

    # 图像统一样式与保存
    plt.axhline(1.0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    plt.title(f'Strict Decile Backtest: CNN Model Long-Short (H-L) Cumulative Returns')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('cnn_strict_decile_comparison.png', dpi=300)
    print("\n✅ 流水线运行完毕！图表已保存至: cnn_strict_decile_comparison.png")