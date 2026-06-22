# %% [markdown]
# ### 终极量化回测流水线：迁移学习 + 严格数据清洗 + 双轨测试(EW/VW) + Excel 全量导出 + 因子多元回归(Alpha t-stat)
# %%
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import warnings
from tqdm import tqdm
import statsmodels.api as sm

warnings.filterwarnings('ignore')

# ================= 1. 核心流水线配置 =================
CSV_DIR = 'Standardized_US_Share_Data'  # 👉 切换为美股原始数据文件夹
TRANSACTION_COST = 0.0001
FORWARD_DAYS = 5
ANN_FACTOR = 52
TRANSFER_SCENARIOS = ['20d_to_5d', '60d_to_5d']
SIGNALS = ['prob', 'MOM_signal', 'STR_signal', 'WSTR_signal', 'TREND_signal', 'Volatility', 'Size']

# ================= 2. 底层数据清洗与加载模块 =================
def get_cleaned_paper_data(csv_dir, df_pred):
    all_rets = []
    raw_codes = df_pred['code'].unique()

    for raw_code in tqdm(raw_codes, desc="Cleaning & Loading US Data"):
        file_path = os.path.join(csv_dir, f"{raw_code}.csv")
        if not os.path.exists(file_path):
            continue

        df = pd.read_csv(file_path)
        df.columns = df.columns.str.strip()

        if not {'date', 'close', 'high', 'open', 'volume', 'market_cap'}.issubset(df.columns):
            continue

        df = df.dropna(subset=['close', 'date', 'volume'])
        df = df[(df['volume'] > 0) & (df['close'] > 0.01)]

        df['prev_close'] = df['close'].shift(1)
        df['is_limit_up'] = (df['close'] >= df['prev_close'] * 1.50) & (df['close'] == df['high'])
        df = df[df['is_limit_up'] == False]

        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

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

# ================= 3. 全策略 IC 计算模块 =================
def evaluate_ic_metrics(df_base, top_n=None):
    df_eval = df_base.copy()
    if top_n is not None:
        df_eval = df_eval.groupby('date').apply(lambda x: x.nlargest(top_n, 'market_cap')).reset_index(drop=True)

    daily_ic_list = []
    for date, group in df_eval.groupby('date'):
        if len(group) < 30: continue
        available_sigs = [sig for sig in SIGNALS if sig in group.columns]
        corr_matrix = group[available_sigs + ['real_next_ret']].corr(method='spearman')

        ic_dict = {'date': date}
        for sig in available_sigs:
            ic_dict[f'{sig}_IC'] = corr_matrix.loc[sig, 'real_next_ret']
        daily_ic_list.append(ic_dict)

    daily_ic_df = pd.DataFrame(daily_ic_list).set_index('date')

    summary_list = []
    for sig in SIGNALS:
        col = f'{sig}_IC'
        if col in daily_ic_df.columns:
            mean_ic = daily_ic_df[col].mean()
            std_ic = daily_ic_df[col].std()
            icir = mean_ic / std_ic if std_ic != 0 else 0
            win_rate = (daily_ic_df[col] > 0).mean()
            ic_gt_02_rate = (daily_ic_df[col].abs() > 0.02).mean()

            summary_list.append({
                'Strategy': sig.replace('_signal', '') if '_signal' in sig else 'US_CNN (prob)',
                'Rank_IC_Mean': mean_ic, 'IC_Std': std_ic, 'ICIR': icir,
                'IC_Win_Rate': win_rate, '|IC|>0.02': ic_gt_02_rate
            })

    return pd.DataFrame(summary_list), daily_ic_df

# ================= 4. 收益率与摩擦成本计算 =================
def calc_turnover_and_net_return(df_group, cost_rate, weight_method='equal'):
    if weight_method == 'value':
        df_group['weight'] = df_group['market_cap'] / df_group.groupby('date')['market_cap'].transform('sum')
    else:
        df_group['weight'] = 1.0 / df_group.groupby('date')['code'].transform('count')
    df_clean = df_group.drop_duplicates(subset=['date', 'code'])

    # 使用 pivot_table 并指定聚合函数，防止意外重复数据导致报错
    w_t = df_clean.pivot_table(index='date', columns='code', values='weight', aggfunc='first').fillna(0)
    r_t = df_clean.pivot_table(index='date', columns='code', values='real_next_ret', aggfunc='first').fillna(0)
    # --- 修改部分结束 ---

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

# ================= 5. 回测场景运行主引擎 =================
def run_backtest_scenario(df_base, scenario_name, signal_col, top_n, apply_cost):
    current_cost_rate = TRANSACTION_COST if apply_cost else 0.0
    cost_status = "WITH COSTS" if apply_cost else "NO COSTS"

    if signal_col == 'prob':
        print(f"\n[{scenario_name} | Signal: {signal_col} | {cost_status}]")

    df_bt = df_base.copy()
    if top_n is not None:
        df_bt = df_bt.groupby('date').apply(lambda x: x.nlargest(top_n, 'market_cap')).reset_index(drop=True)

    if signal_col == 'prob':
        df_bt['pred_up'] = (df_bt[signal_col] > 0.5).astype(int)
    else:
        df_bt['pred_up'] = (df_bt[signal_col] > 0).astype(int)

    df_bt['real_up'] = (df_bt['real_next_ret'] > 0).astype(int)
    accuracy = (df_bt['pred_up'] == df_bt['real_up']).mean()

    df_bt = df_bt.sort_values(['code', 'date']).reset_index(drop=True)
    df_bt['pct_rank'] = df_bt.groupby('date')[signal_col].rank(pct=True, ascending=True)
    df_bt['decile'] = np.ceil(df_bt['pct_rank'] * 10).clip(1, 10).astype(int)

    port_rets_dict = {}
    turn_series_ew, turn_series_vw = pd.Series(dtype=float), pd.Series(dtype=float)

    for d in range(1, 11):
        df_d = df_bt[df_bt['decile'] == d].copy()
        if df_d.empty: continue

        raw_ret_ew, net_ret_ew, turn_ew = calc_turnover_and_net_return(df_d, cost_rate=current_cost_rate, weight_method='equal')
        port_rets_dict[f'Decile_{d}_Raw_EW'] = raw_ret_ew
        port_rets_dict[f'Decile_{d}_Result_EW'] = net_ret_ew

        raw_ret_vw, net_ret_vw, turn_vw = calc_turnover_and_net_return(df_d, cost_rate=current_cost_rate, weight_method='value')
        port_rets_dict[f'Decile_{d}_Raw_VW'] = raw_ret_vw
        port_rets_dict[f'Decile_{d}_Result_VW'] = net_ret_vw

        if d == 10:
            turn_series_ew = turn_ew
            turn_series_vw = turn_vw

    cnn_ret_df = pd.DataFrame(port_rets_dict)

    for w_type in ['EW', 'VW']:
        if f'Decile_10_Raw_{w_type}' in cnn_ret_df.columns and f'Decile_1_Raw_{w_type}' in cnn_ret_df.columns:
            cnn_ret_df[f'H-L_Raw_{w_type}'] = cnn_ret_df[f'Decile_10_Raw_{w_type}'] - cnn_ret_df[f'Decile_1_Raw_{w_type}']
            cost_d10 = cnn_ret_df[f'Decile_10_Raw_{w_type}'] - cnn_ret_df[f'Decile_10_Result_{w_type}']
            cost_d1 = cnn_ret_df[f'Decile_1_Raw_{w_type}'] - cnn_ret_df[f'Decile_1_Result_{w_type}']
            cnn_ret_df[f'H-L_Result_{w_type}'] = cnn_ret_df[f'H-L_Raw_{w_type}'] - (cost_d10 + cost_d1)
        else:
            cnn_ret_df[f'H-L_Result_{w_type}'] = 0

    MONTHLY_SCALE_FACTOR = 52 / 12

    avg_turn_w_ew = turn_series_ew.mean() if not turn_series_ew.empty else 0
    avg_turn_w_vw = turn_series_vw.mean() if not turn_series_vw.empty else 0

    if signal_col == 'prob':
        print(f"Accuracy: {accuracy:.4f}")
        print(f"EW Turnover -> Monthly: {avg_turn_w_ew * MONTHLY_SCALE_FACTOR:.4f} | Weekly: {avg_turn_w_ew:.4f}")
        print(f"VW Turnover -> Monthly: {avg_turn_w_vw * MONTHLY_SCALE_FACTOR:.4f} | Weekly: {avg_turn_w_vw:.4f}")

        print(f"\n[Equal Weight (EW) Performance]")
        print(f"{'Strategy':<16} | {'Ann Ret':<8} | {'Ann Vol':<8} | {'Sharpe':<8} | {'Max DD':<8} | {'Mean_Ret t-stat'}")
        print("-" * 75)
        for col in ['Decile_10_Result_EW', 'H-L_Result_EW']:
            if col in cnn_ret_df.columns:
                v = eval_metrics(cnn_ret_df[col])
                print(f"{col:<16} | {v[0]:>8.4f} | {v[1]:>8.4f} | {v[2]:>8.4f} | {v[3]:>8.4f} | {v[4]:>8.4f}")

    return cnn_ret_df, accuracy, avg_turn_w_ew, avg_turn_w_vw

# ================= 6. 总引擎执行 =================
if __name__ == "__main__":
    plt.figure(figsize=(14, 8))
    colors = {'20d_to_5d': 'blue', '60d_to_5d': 'green'}

    for config in TRANSFER_SCENARIOS:
        print(f"\n{'=' * 20} INITIALIZING TRANSFER PIPELINE [{config.upper()}] {'=' * 20}")

        # 👉 读取 US预测结果
        pred_path = f'cnn_transfer_predictions_US_{config}.csv'

        if not os.path.exists(pred_path):
            print(f"Missing prediction file: {pred_path}. Skipping...")
            continue

        df_pred = pd.read_csv(pred_path)
        df_pred['date'] = pd.to_datetime(df_pred['date'])

        df_paper = get_cleaned_paper_data(CSV_DIR, df_pred)
        df_merged = pd.merge(df_pred, df_paper, on=['date', 'code'], how='inner')

        print("\n[Applying Strict Friday-to-Friday Logic...]")
        df_friday = df_merged[df_merged['date'].dt.dayofweek == 4].copy()
        df_friday = df_friday.sort_values(['code', 'date'])
        df_friday['real_next_ret'] = df_friday.groupby('code')['close'].shift(-1) / df_friday['close'] - 1

        df_friday = df_friday.dropna(subset=['real_next_ret'])
        df_friday = df_friday[df_friday['real_next_ret'].abs() < 0.80]

        print(f"\n[Interpreting CNN Box: Feature Correlation for {config.upper()}...]")
        interp_factors = ['MOM_signal', 'STR_signal', 'WSTR_signal', 'TREND_signal', 'Volatility', 'Size']
        valid_cols = ['prob'] + [f for f in interp_factors if f in df_friday.columns]

        weekly_corr = df_friday.groupby('date')[valid_cols].corr(method='spearman').xs('prob', level=1)[interp_factors]
        avg_corr_summary = weekly_corr.mean().reset_index()
        avg_corr_summary.columns = ['Feature', 'Time_Series_Avg_Rank_Corr']

        print(f"\n[Evaluating Signal IC for {config.upper()}...]")
        ic_summary_all, daily_ic_all = evaluate_ic_metrics(df_friday, top_n=None)
        ic_summary_t500, daily_ic_t500 = evaluate_ic_metrics(df_friday, top_n=500)

        perf_summary_all, perf_summary_t500 = [], []
        dict_all_returns = {}
        cnn_ret_all_nocost, cnn_ret_all_cost, cnn_ret_t500_nocost, cnn_ret_t500_cost = None, None, None, None
        prob_acc_all, prob_turn_ew_all, prob_turn_vw_all = 0, 0, 0
        prob_acc_t500, prob_turn_ew_t500, prob_turn_vw_t500 = 0, 0, 0

        for sig in SIGNALS:
            if sig not in df_friday.columns: continue

            ret_cost_all, acc_all, turn_w_ew, turn_w_vw = run_backtest_scenario(
                df_friday, "All Stocks", signal_col=sig, top_n=None, apply_cost=True)
            dict_all_returns[sig] = ret_cost_all

            if sig == 'prob':
                cnn_ret_all_nocost, _, _, _ = run_backtest_scenario(
                    df_friday, "All Stocks", signal_col='prob', top_n=None, apply_cost=False)
                cnn_ret_all_cost = ret_cost_all
                prob_acc_all, prob_turn_ew_all, prob_turn_vw_all = acc_all, turn_w_ew, turn_w_vw

            ann_ret_ew, ann_vol_ew, sharpe_ew, max_dd_ew = eval_metrics(ret_cost_all['H-L_Result_EW'])[:4] if 'H-L_Result_EW' in ret_cost_all.columns else (0, 0, 0, 0)
            ann_ret_vw, ann_vol_vw, sharpe_vw, max_dd_vw = eval_metrics(ret_cost_all['H-L_Result_VW'])[:4] if 'H-L_Result_VW' in ret_cost_all.columns else (0, 0, 0, 0)

            perf_summary_all.append({
                'Signal': sig, 'Accuracy': acc_all, 'EW_Weekly_Turnover': turn_w_ew, 'VW_Weekly_Turnover': turn_w_vw,
                'EW_Ann_Ret': ann_ret_ew, 'EW_Sharpe': sharpe_ew, 'EW_Max_DD': max_dd_ew,
                'VW_Ann_Ret': ann_ret_vw, 'VW_Sharpe': sharpe_vw, 'VW_Max_DD': max_dd_vw
            })

            ret_cost_t500, acc_t500, turn_w_t500_ew, turn_w_t500_vw = run_backtest_scenario(
                df_friday, "Top 500", signal_col=sig, top_n=500, apply_cost=True)

            if sig == 'prob':
                cnn_ret_t500_nocost, _, _, _ = run_backtest_scenario(
                    df_friday, "Top 500", signal_col='prob', top_n=500, apply_cost=False)
                cnn_ret_t500_cost = ret_cost_t500
                prob_acc_t500, prob_turn_ew_t500, prob_turn_vw_t500 = acc_t500, turn_w_t500_ew, turn_w_t500_vw

            ann_ret_t_ew, _, sharpe_t_ew, max_dd_t_ew = eval_metrics(ret_cost_t500['H-L_Result_EW'])[:4] if 'H-L_Result_EW' in ret_cost_t500.columns else (0, 0, 0, 0)
            ann_ret_t_vw, _, sharpe_t_vw, max_dd_t_vw = eval_metrics(ret_cost_t500['H-L_Result_VW'])[:4] if 'H-L_Result_VW' in ret_cost_t500.columns else (0, 0, 0, 0)

            perf_summary_t500.append({
                'Signal': sig, 'Accuracy': acc_t500, 'EW_Weekly_Turnover': turn_w_t500_ew,
                'VW_Weekly_Turnover': turn_w_t500_vw,
                'EW_Ann_Ret': ann_ret_t_ew, 'EW_Sharpe': sharpe_t_ew, 'EW_Max_DD': max_dd_t_ew,
                'VW_Ann_Ret': ann_ret_t_vw, 'VW_Sharpe': sharpe_t_vw, 'VW_Max_DD': max_dd_t_vw
            })

        df_perf_summary_all = pd.DataFrame(perf_summary_all)
        df_perf_summary_t500 = pd.DataFrame(perf_summary_t500)

        print(f"\n[{config.upper()} - 多元因子回归分析 (Fama-French 回归)]")
        mkt_rf_ew = df_friday.groupby('date')['real_next_ret'].mean()

        def vw_mean(group):
            if group['market_cap'].sum() == 0: return group['real_next_ret'].mean()
            return np.average(group['real_next_ret'], weights=group['market_cap'])

        mkt_rf_vw = df_friday.groupby('date').apply(vw_mean)

        reg_data = pd.DataFrame({
            'CNN_HL_EW': dict_all_returns['prob']['H-L_Result_EW'],
            'MOM_HL_EW': dict_all_returns['MOM_signal']['H-L_Result_EW'],
            'STR_HL_EW': dict_all_returns['STR_signal']['H-L_Result_EW'],
            'WSTR_HL_EW': dict_all_returns['WSTR_signal']['H-L_Result_EW'],
            'TREND_HL_EW': dict_all_returns['TREND_signal']['H-L_Result_EW'],
            'Mkt_Rf_EW': mkt_rf_ew,
            'CNN_HL_VW': dict_all_returns['prob']['H-L_Result_VW'],
            'MOM_HL_VW': dict_all_returns['MOM_signal']['H-L_Result_VW'],
            'STR_HL_VW': dict_all_returns['STR_signal']['H-L_Result_VW'],
            'WSTR_HL_VW': dict_all_returns['WSTR_signal']['H-L_Result_VW'],
            'TREND_HL_VW': dict_all_returns['TREND_signal']['H-L_Result_VW'],
            'Mkt_Rf_VW': mkt_rf_vw
        }).dropna()

        X_ew = sm.add_constant(reg_data[['Mkt_Rf_EW', 'MOM_HL_EW', 'STR_HL_EW', 'WSTR_HL_EW', 'TREND_HL_EW']])
        ols_model_ew = sm.OLS(reg_data['CNN_HL_EW'], X_ew).fit()
        print("\n--- [Equal Weight Regression] ---")
        print(ols_model_ew.summary())

        X_vw = sm.add_constant(reg_data[['Mkt_Rf_VW', 'MOM_HL_VW', 'STR_HL_VW', 'WSTR_HL_VW', 'TREND_HL_VW']])
        ols_model_vw = sm.OLS(reg_data['CNN_HL_VW'], X_vw).fit()
        print("\n--- [Value Weight Regression] ---")
        print(ols_model_vw.summary())

        df_reg_summary = pd.DataFrame([{
            'Weight_Type': 'Equal_Weight',
            'Alpha (Intercept)': ols_model_ew.params['const'], 'Alpha t-stat': ols_model_ew.tvalues['const'],
            'Mkt_Rf Coef': ols_model_ew.params['Mkt_Rf_EW'], 'Mkt_Rf t-stat': ols_model_ew.tvalues['Mkt_Rf_EW'],
            'Momentum Coef': ols_model_ew.params['MOM_HL_EW'], 'Momentum t-stat': ols_model_ew.tvalues['MOM_HL_EW'],
            'STR Coef': ols_model_ew.params['STR_HL_EW'], 'STR t-stat': ols_model_ew.tvalues['STR_HL_EW'],
            'WSTR Coef': ols_model_ew.params['WSTR_HL_EW'], 'WSTR t-stat': ols_model_ew.tvalues['WSTR_HL_EW'],
            'TREND Coef': ols_model_ew.params['TREND_HL_EW'], 'TREND t-stat': ols_model_ew.tvalues['TREND_HL_EW'],
            'R-squared': ols_model_ew.rsquared, 'Adj R-squared': ols_model_ew.rsquared_adj
        }, {
            'Weight_Type': 'Value_Weight',
            'Alpha (Intercept)': ols_model_vw.params['const'], 'Alpha t-stat': ols_model_vw.tvalues['const'],
            'Mkt_Rf Coef': ols_model_vw.params['Mkt_Rf_VW'], 'Mkt_Rf t-stat': ols_model_vw.tvalues['Mkt_Rf_VW'],
            'Momentum Coef': ols_model_vw.params['MOM_HL_VW'], 'Momentum t-stat': ols_model_vw.tvalues['MOM_HL_VW'],
            'STR Coef': ols_model_vw.params['STR_HL_VW'], 'STR t-stat': ols_model_vw.tvalues['STR_HL_VW'],
            'WSTR Coef': ols_model_vw.params['WSTR_HL_VW'], 'WSTR t-stat': ols_model_vw.tvalues['WSTR_HL_VW'],
            'TREND Coef': ols_model_vw.params['TREND_HL_VW'], 'TREND t-stat': ols_model_vw.tvalues['TREND_HL_VW'],
            'R-squared': ols_model_vw.rsquared, 'Adj R-squared': ols_model_vw.rsquared_adj
        }])

        if cnn_ret_all_cost is not None and 'H-L_Result_EW' in cnn_ret_all_cost.columns:
            cnn_ret_all_cost['Cum_Return'] = (1 + cnn_ret_all_cost['H-L_Result_EW']).cumprod()
            cnn_ret_all_nocost['Cum_Return'] = (1 + cnn_ret_all_nocost['H-L_Result_EW']).cumprod()
            # 👉 图例修正：标注 US Transfer
            plt.plot(cnn_ret_all_nocost['Cum_Return'], label=f'US Transfer {config} EW (No Cost)',
                     color=colors.get(config, 'black'), alpha=0.9)
            plt.plot(cnn_ret_all_cost['Cum_Return'], label=f'US Transfer {config} EW (Net Cost)',
                     color=colors.get(config, 'black'), linestyle='--', alpha=0.9)

        # 👉 导出 Excel 命名修正防覆盖
        excel_filename = f'cnn_transfer_US_{config}_comprehensive_results.xlsx'
        print(f"\nExporting complete US data for {config} to: {excel_filename} ...")

        df_ic_all_reset = daily_ic_all.reset_index()
        df_ret_all_reset = cnn_ret_all_cost.reset_index()
        df_plot_all = pd.merge(
            df_ic_all_reset,
            df_ret_all_reset[['date', 'H-L_Result_EW', 'Cum_Return']],
            on='date', how='inner'
        )

        if cnn_ret_t500_cost is not None and 'Cum_Return' in cnn_ret_t500_cost.columns:
            df_ic_t500_reset = daily_ic_t500.reset_index()
            df_ret_t500_reset = cnn_ret_t500_cost.reset_index()
            df_plot_t500 = pd.merge(
                df_ic_t500_reset,
                df_ret_t500_reset[['date', 'H-L_Result_EW', 'Cum_Return']],
                on='date', how='inner'
            )

        with pd.ExcelWriter(excel_filename) as writer:
            pd.DataFrame({
                'Metric': ['CNN Accuracy (All)', 'CNN Accuracy (Top500)', 'CNN Weekly Turnover EW (All)',
                           'CNN Weekly Turnover VW (All)', 'CNN Weekly Turnover EW (Top500)',
                           'CNN Weekly Turnover VW (Top500)'],
                'Value': [prob_acc_all, prob_acc_t500, prob_turn_ew_all, prob_turn_vw_all, prob_turn_ew_t500,
                          prob_turn_vw_t500]
            }).to_excel(writer, sheet_name='Base_Metrics', index=False)

            df_reg_summary.to_excel(writer, sheet_name='Factor_Regression_Analysis', index=False)
            df_perf_summary_all.to_excel(writer, sheet_name='All_Factors_Perf_AllStocks', index=False)
            df_perf_summary_t500.to_excel(writer, sheet_name='All_Factors_Perf_Top500', index=False)
            ic_summary_all.to_excel(writer, sheet_name='IC_Summary_AllStocks', index=False)
            ic_summary_t500.to_excel(writer, sheet_name='IC_Summary_Top500', index=False)
            avg_corr_summary.to_excel(writer, sheet_name='CNN黑盒解释_Feature_Corr', index=False)
            weekly_corr.reset_index().to_excel(writer, sheet_name='Weekly_Feature_Corr', index=False)
            df_plot_all.to_excel(writer, sheet_name='绘图专用_AllStocks', index=False)

            if cnn_ret_t500_cost is not None and 'Cum_Return' in cnn_ret_t500_cost.columns:
                df_plot_t500.to_excel(writer, sheet_name='绘图专用_Top500', index=False)

            daily_ic_all.reset_index().to_excel(writer, sheet_name='Weekly_IC_AllStocks', index=False)
            daily_ic_t500.reset_index().to_excel(writer, sheet_name='Weekly_IC_Top500', index=False)

            if cnn_ret_t500_cost is not None:
                cnn_ret_t500_cost.reset_index().to_excel(writer, sheet_name='Returns_Top500_Cost', index=False)

            for sig_name, ret_df in dict_all_returns.items():
                sheet_n = f'Decile_Rets_{sig_name}'[:31]
                ret_df.reset_index().to_excel(writer, sheet_name=sheet_n, index=False)

    plt.axhline(1.0, color='black', linestyle=':', alpha=0.5)
    # 👉 标题与保存路径防覆盖
    plt.title('A->US Market Transfer Learning: H-L Cumulative Returns(2020-2024)(EW)')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('A_cnn_transfer_US_comprehensive.png', dpi=300)
    print("\n✅ US Transfer pipeline completed. Dual-track analysis exported!")