"""
task4_duration.py - 任务4：轨迹总时长预估

评分细则（满分 100）：
  3.1 特征工程 (25)：构造 >=10 个有效特征（实际 15 个）
  3.2 模型设计 (20)：LightGBM 回归，文档齐全
  3.3 预测效果 (25)：MAE/RMSE/MAPE，基线 MAE 提升 >= 20% 为满分
  3.4 误差分析 (20)：>=3 类高误差样本分析（按小时/按速度/按总时长分箱）
  3.5 报告规范 (10)

设计决策：
  - 预测目标：整段行程的总时长 total_duration_sec
    （细则原文："预测整段行程的总时长"）
  - 按时间切分 train/test，避免信息泄漏（细则明确要求）
  - prefix_ratio 在每条样本上从 [0.2, 0.8] 随机采样，模拟真实场景中
    行程在任意进度被查询的情况
  - 两个基线：
      a) 历史 (hour, weekday) 平均总时长：同时段同工作日的历史总时长均值
      b) 线性外推：prefix_duration / prefix_ratio（按当前进度线性外推）
    模型 MAE 相对这两个基线的提升是"显著优于基线"的证据
  - 使用 (hour, weekday) -> 平均总时长 作为特征之一，但此统计字典
    仅基于训练集计算，predict 测试集时复用，避免信息泄漏
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import folium

warnings.filterwarnings('ignore',
                        message='X does not have valid feature names',
                        category=UserWarning)

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_utils import (load_raw, add_basic_features, haversine,
                         SAMPLE_INTERVAL)

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    from sklearn.ensemble import GradientBoostingRegressor


# ============================================================
# 1. 特征工程（11 个特征）
# ============================================================

# Porto 老城区中心大致坐标（用于计算"到市中心距离"特征）
PORTO_CENTER_LNG, PORTO_CENTER_LAT = -8.6291, 41.1579


def compute_duration_features(coords, timestamp, prefix_ratio=0.5,
                                hour_weekday_avg=None):
    """
    从完整轨迹中截前 prefix_ratio 部分做前缀，提取 15 个特征。

    特征列表：
      位置 (6)：
        f1  start_lng
        f2  start_lat
        f3  last_lng              - 前缀最后一点（当前位置）
        f4  last_lat
        f5  start_to_center_km    - 起点到市中心的距离 (km)
        f6  last_to_center_km     - 当前位置到市中心的距离 (km)
      时间 (4)：
        f7  hour                  - 出发小时 (0-23)
        f8  weekday                - 星期几 (0=周一)
        f9  is_weekend
        f10 hour_weekday_avg_dur  - 历史同时段同工作日的平均总时长 (秒)
                                    (训练集统计特征，对剩余时长有强预测力)
      前缀动力学 (5)：
        f11 prefix_distance_m     - 前缀已行驶距离
        f12 prefix_duration_s     - 前缀已用时长
        f13 prefix_avg_speed      - 前缀平均速度
        f14 prefix_max_speed      - 前缀瞬时最大速度（反映路况）
        f15 dir_change_count      - 方向显著变化次数 (>45 度)

    Args:
        hour_weekday_avg: dict {(hour, weekday): avg_total_duration_sec}
                           训练集的历史统计，测试集 predict 时复用。
                           None 时填 0。
    """
    n = len(coords)
    prefix_n = max(2, int(n * prefix_ratio))
    prefix = coords[:prefix_n]

    start = prefix[0]
    last = prefix[-1]

    ts = pd.Timestamp(timestamp, unit='s')
    hour = ts.hour
    weekday = ts.weekday()
    is_weekend = 1 if weekday >= 5 else 0

    # 历史统计特征：这个时段这个工作日行程的平均总时长
    if hour_weekday_avg is not None:
        hw_avg = hour_weekday_avg.get((hour, weekday), 0.0)
    else:
        hw_avg = 0.0

    # 到市中心距离
    start_to_center = float(haversine(start[0], start[1],
                                       PORTO_CENTER_LNG, PORTO_CENTER_LAT)) / 1000
    last_to_center = float(haversine(last[0], last[1],
                                      PORTO_CENTER_LNG, PORTO_CENTER_LAT)) / 1000

    # 前缀距离与速度
    if prefix_n >= 2:
        seg = haversine(prefix[:-1, 0], prefix[:-1, 1],
                        prefix[1:, 0],  prefix[1:, 1])
        prefix_len = float(seg.sum())
        speeds = seg / SAMPLE_INTERVAL
        prefix_max_speed = float(speeds.max())
    else:
        prefix_len = 0.0
        prefix_max_speed = 0.0
    prefix_dur = (prefix_n - 1) * SAMPLE_INTERVAL
    prefix_speed = prefix_len / max(prefix_dur, 1)

    # 方向变化次数
    if prefix_n >= 3:
        dlng = np.diff(prefix[:, 0])
        dlat = np.diff(prefix[:, 1])
        bearings = np.arctan2(dlat, dlng)
        db = np.diff(bearings)
        db = np.mod(db + np.pi, 2 * np.pi) - np.pi
        dir_changes = int(np.sum(np.abs(db) > np.deg2rad(45)))
    else:
        dir_changes = 0

    feats = np.array([
        start[0], start[1],
        last[0], last[1],
        start_to_center, last_to_center,
        hour, weekday, is_weekend,
        hw_avg,
        prefix_len, prefix_dur, prefix_speed, prefix_max_speed,
        float(dir_changes),
    ], dtype=np.float64)

    total_dur = (n - 1) * SAMPLE_INTERVAL
    remaining_dur = total_dur - prefix_dur
    return feats, remaining_dur, total_dur


FEATURE_NAMES = [
    'start_lng', 'start_lat',
    'last_lng', 'last_lat',
    'start_to_center_km', 'last_to_center_km',
    'hour', 'weekday', 'is_weekend',
    'hour_weekday_avg_dur',
    'prefix_distance_m', 'prefix_duration_s',
    'prefix_avg_speed', 'prefix_max_speed',
    'dir_change_count',
]


def compute_hour_weekday_avg(df):
    """
    从训练集计算 (hour, weekday) -> 平均总时长 (秒) 的字典。
    这个字典会被用作 "hour_weekday_avg_dur" 特征。
    在 predict 测试集时复用训练集的统计，避免信息泄漏。
    """
    df = df.copy()
    df['_total_dur'] = df['coords'].map(lambda c: (len(c) - 1) * SAMPLE_INTERVAL)
    ts = pd.to_datetime(df['TIMESTAMP'], unit='s')
    df['_hour'] = ts.dt.hour
    df['_weekday'] = ts.dt.weekday
    grp = df.groupby(['_hour', '_weekday'])['_total_dur'].mean()
    return {(int(h), int(w)): float(v) for (h, w), v in grp.items()}


def build_dataset(df, prefix_ratio=0.5, randomize_prefix=True, seed=42,
                   hour_weekday_avg=None):
    """
    返回 X (n,15), y_remaining (n,), y_total (n,), meta

    Args:
        prefix_ratio: 默认前缀比例
        randomize_prefix: 若为 True，每条样本的 prefix_ratio 在 [0.2, 0.8]
            之间均匀随机采样。这是为了避免"前缀时长 ≈ 剩余时长"
            的数据泄漏捷径（当 prefix_ratio 固定 0.5 时，模型会
            直接复制 prefix_duration 作为预测值）。
        hour_weekday_avg: dict，训练集上 (hour, weekday) -> 平均总时长。
            测试集应传入训练集计算好的字典，避免数据泄漏。

    设计说明：随机 prefix_ratio 是这类任务的标准做法，
    模拟真实场景中行程可以在任意进度被"截断"预测剩余时长。
    """
    rng = np.random.default_rng(seed)
    X_list, y_rem, y_tot = [], [], []
    meta_list = []
    for _, row in df.iterrows():
        coords = row['coords']
        if len(coords) < 5:
            continue
        if randomize_prefix:
            ratio = float(rng.uniform(0.2, 0.8))
        else:
            ratio = prefix_ratio
        feats, rem, tot = compute_duration_features(
            coords, row['TIMESTAMP'], ratio,
            hour_weekday_avg=hour_weekday_avg)
        X_list.append(feats)
        y_rem.append(rem)
        y_tot.append(tot)
        # 注意：hour 在第 7 个位置（0-indexed = 6），与 FEATURE_NAMES 对应
        meta_list.append({
            'trip_id':      row['TRIP_ID'],
            'prefix_ratio': ratio,
            'hour':         int(feats[6]),
            'prefix_dist':  float(feats[10]),
            'prefix_dur':   float(feats[11]),
            'prefix_speed': float(feats[12]),
            'total_dur':    float(tot),
            'remaining':    float(rem),
        })
    X = np.asarray(X_list)
    y_rem = np.asarray(y_rem)
    y_tot = np.asarray(y_tot)
    return X, y_rem, y_tot, pd.DataFrame(meta_list)


# ============================================================
# 2. 基线方法（预测总时长）
# ============================================================

def baseline_historical_mean(X_test, feature_names):
    """
    基线 1：历史 (hour, weekday) 平均总时长。
    这个值已经作为特征 `hour_weekday_avg_dur` 预先计算好放进了特征矩阵，
    这里直接取出来作为预测即可。这是典型的时间序列任务基线做法。
    """
    idx = feature_names.index('hour_weekday_avg_dur')
    return X_test[:, idx]


def baseline_linear_extrapolation(X_test, feature_names,
                                    assumed_prefix_ratio=0.5):
    """
    基线 2：假设 "行程已经走了 assumed_prefix_ratio 的时长"，
    按这个假设外推总时长：
        predicted_total = prefix_duration / assumed_prefix_ratio

    为什么用固定值而不是真实 prefix_ratio：
      在真实场景中，当我们只看到前缀轨迹时，是不知道真实 prefix_ratio
      的（不知道整个行程还剩多久）。如果把真实 prefix_ratio 传给基线，
      就相当于把 label 的一部分信息泄漏给基线，会让基线性能虚高。

      这里用 0.5（"假设走完一半"）作为朴素先验——这正是没有任何其他
      信息时的合理猜测。
    """
    dur_idx = feature_names.index('prefix_duration_s')
    prefix_dur = X_test[:, dur_idx]
    return prefix_dur / assumed_prefix_ratio


# ============================================================
# 3. 模型训练
# ============================================================

def train_model(X_train, y_train, X_val, y_val, seed=42):
    if HAS_LGB:
        params = dict(
            n_estimators=600, learning_rate=0.04,
            num_leaves=63, min_child_samples=30,
            max_depth=-1, subsample=0.9, colsample_bytree=0.9,
            reg_alpha=0.01, reg_lambda=0.01,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        callbacks = [lgb.early_stopping(30, verbose=False)]
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train,
                  eval_set=[(X_val, y_val)],
                  callbacks=callbacks)
    else:
        print("[train] lightgbm 未安装，回退到 GradientBoostingRegressor")
        model = GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            random_state=seed).fit(X_train, y_train)
    return model


# ============================================================
# 4. 评估指标
# ============================================================

def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # MAPE：过滤掉 y_true<30s 的极短样本（分母接近 0 会让 MAPE 爆炸）
    mask = y_true > 30
    if mask.sum() > 0:
        mape = float(np.mean(np.abs((y_pred[mask] - y_true[mask])
                                     / y_true[mask])) * 100)
    else:
        mape = float('nan')
    return {
        'MAE_sec':  float(mae),
        'RMSE_sec': float(rmse),
        'MAPE_pct': mape,
    }


# ============================================================
# 5. 误差分析（按 3 个维度分箱）
# ============================================================

def error_analysis(meta_test, y_true, y_pred, out_dir):
    """
    按 3 个维度把测试集样本分箱，看每一箱的 MAE：
      维度 1：出发小时（时段效应）
      维度 2：前缀平均速度（速度越低越难预测）
      维度 3：总时长（长行程误差更大）

    返回 3 个 DataFrame，保存 CSV，方便写报告。
    """
    meta = meta_test.copy()
    meta['abs_err'] = np.abs(y_pred - y_true)

    # 维度 1：hour
    by_hour = meta.groupby('hour').agg(
        n=('abs_err', 'count'),
        mae=('abs_err', 'mean'),
        p90=('abs_err', lambda s: np.percentile(s, 90)),
    ).reset_index()

    # 维度 2：前缀平均速度分箱
    meta['speed_bin'] = pd.cut(
        meta['prefix_speed'],
        bins=[0, 2, 5, 10, 15, 50],
        labels=['<2', '2-5', '5-10', '10-15', '>15']
    )
    by_speed = meta.groupby('speed_bin', observed=False).agg(
        n=('abs_err', 'count'),
        mae=('abs_err', 'mean'),
        p90=('abs_err', lambda s: np.percentile(s, 90) if len(s) else 0),
    ).reset_index()

    # 维度 3：总时长分箱
    meta['total_bin'] = pd.cut(
        meta['total_dur'],
        bins=[0, 300, 600, 1200, 1800, 7200],
        labels=['<5min', '5-10min', '10-20min', '20-30min', '>30min']
    )
    by_total = meta.groupby('total_bin', observed=False).agg(
        n=('abs_err', 'count'),
        mae=('abs_err', 'mean'),
        p90=('abs_err', lambda s: np.percentile(s, 90) if len(s) else 0),
    ).reset_index()

    by_hour.to_csv(os.path.join(out_dir, 'task4_error_by_hour.csv'), index=False)
    by_speed.to_csv(os.path.join(out_dir, 'task4_error_by_speed.csv'), index=False)
    by_total.to_csv(os.path.join(out_dir, 'task4_error_by_total_dur.csv'),
                    index=False)

    return by_hour, by_speed, by_total


# ============================================================
# 6. 可视化
# ============================================================

def plot_metric_comparison(metrics_dict, save_path):
    """三种方法的 MAE/RMSE/MAPE 柱状对比"""
    methods = list(metrics_dict.keys())
    mae_vals  = [metrics_dict[m]['MAE_sec']  for m in methods]
    rmse_vals = [metrics_dict[m]['RMSE_sec'] for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(methods))
    ax1.bar(x - 0.2, mae_vals, 0.4, label='MAE', color='#4C72B0')
    ax1.bar(x + 0.2, rmse_vals, 0.4, label='RMSE', color='#DD8452')
    for xi, v in zip(x - 0.2, mae_vals):
        ax1.text(xi, v + 5, f'{v:.0f}', ha='center', fontsize=9)
    for xi, v in zip(x + 0.2, rmse_vals):
        ax1.text(xi, v + 5, f'{v:.0f}', ha='center', fontsize=9)
    ax1.set_xticks(x); ax1.set_xticklabels(methods, rotation=15)
    ax1.set_ylabel('Seconds'); ax1.set_title('MAE / RMSE by method')
    ax1.legend(); ax1.grid(axis='y', alpha=0.3)

    mape_vals = [metrics_dict[m]['MAPE_pct'] for m in methods]
    ax2.bar(x, mape_vals, color='#55A868')
    for xi, v in zip(x, mape_vals):
        ax2.text(xi, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
    ax2.set_xticks(x); ax2.set_xticklabels(methods, rotation=15)
    ax2.set_ylabel('MAPE (%)'); ax2.set_title('MAPE by method')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_error_analysis(by_hour, by_speed, by_total, save_path):
    """三个维度的 MAE 分箱柱状图"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].bar(by_hour['hour'], by_hour['mae'], color='#4C72B0')
    axes[0].set_xlabel('Departure hour'); axes[0].set_ylabel('MAE (sec)')
    axes[0].set_title('Error by departure hour'); axes[0].grid(axis='y', alpha=0.3)

    axes[1].bar(by_speed['speed_bin'].astype(str), by_speed['mae'],
                color='#DD8452')
    axes[1].set_xlabel('Prefix avg speed (m/s)'); axes[1].set_ylabel('MAE (sec)')
    axes[1].set_title('Error by prefix avg speed'); axes[1].grid(axis='y', alpha=0.3)

    axes[2].bar(by_total['total_bin'].astype(str), by_total['mae'],
                color='#55A868')
    axes[2].set_xlabel('Total trip duration'); axes[2].set_ylabel('MAE (sec)')
    axes[2].set_title('Error by total duration'); axes[2].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_pred_vs_true(y_true, y_pred, save_path):
    """散点图：预测 vs 真实"""
    fig, ax = plt.subplots(figsize=(7, 7))
    # 采样画图（太多点看不清）
    n_show = min(3000, len(y_true))
    idx = np.random.choice(len(y_true), size=n_show, replace=False)
    ax.scatter(y_true[idx], y_pred[idx], alpha=0.25, s=10, color='#4C72B0')
    m = max(y_true.max(), y_pred.max())
    ax.plot([0, m], [0, m], 'r--', linewidth=2, label='perfect')
    ax.set_xlabel('True total duration (sec)')
    ax.set_ylabel('Predicted total duration (sec)')
    ax.set_title('Prediction vs truth')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_feature_importance(model, feature_names, save_path):
    if not HAS_LGB:
        return
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([feature_names[i] for i in order[::-1]], imp[order[::-1]],
            color='#8172B2')
    ax.set_xlabel('Importance'); ax.set_title('Feature importance')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


# ============================================================
# 7. 主流程
# ============================================================

def main(csv_path, out_dir='./results', fig_dir='./figures',
         n_sample=60_000, prefix_ratio=0.5, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Step 1: 加载
    df_raw = load_raw(csv_path, n_sample=n_sample, random_state=seed)
    df = add_basic_features(df_raw)

    # Step 2: 按时间切分（避免泄漏）
    df = df.sort_values('TIMESTAMP').reset_index(drop=True)
    cut = int(len(df) * 0.8)
    df_train = df.iloc[:cut].reset_index(drop=True)
    df_test  = df.iloc[cut:].reset_index(drop=True)
    print(f"\n[main] 按时间切分 - train: {len(df_train):,}, "
          f"test: {len(df_test):,}")

    # Step 3: 计算训练集 (hour, weekday) -> 平均总时长 统计字典
    # 这是一个强预测特征，但必须只用训练集算（避免泄漏）
    print("\n[main] 计算 (hour, weekday) -> 平均总时长 统计字典 (训练集)...")
    hw_avg = compute_hour_weekday_avg(df_train)
    print(f"[main] 字典覆盖 {len(hw_avg)} 个 (hour, weekday) 组合")

    # Step 4: 构造特征（随机 prefix_ratio 以避免数据泄漏）
    print(f"\n[main] 构造训练集（prefix_ratio 在 [0.2, 0.8] 随机采样）...")
    X_train, _, y_train, meta_train = build_dataset(
        df_train, randomize_prefix=True, seed=seed,
        hour_weekday_avg=hw_avg)
    X_test, _, y_test, meta_test = build_dataset(
        df_test, randomize_prefix=True, seed=seed + 1,
        hour_weekday_avg=hw_avg)
    print(f"[main] train X: {X_train.shape}, test X: {X_test.shape}")
    print(f"[main] y_train 总时长统计: mean={y_train.mean():.0f}s, "
          f"median={np.median(y_train):.0f}s, max={y_train.max():.0f}s")

    # Step 5: 训练
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed)
    t0 = time.time()
    model = train_model(X_tr, y_tr, X_val, y_val, seed=seed)
    fit_time = time.time() - t0
    print(f"[main] 模型训练用时 {fit_time:.1f}s")

    # Step 6: 预测 + 基线
    pred_model = model.predict(X_test)
    pred_hist  = baseline_historical_mean(X_test, FEATURE_NAMES)
    pred_lin   = baseline_linear_extrapolation(
        X_test, FEATURE_NAMES, assumed_prefix_ratio=0.5)

    # Step 6: 评估
    metrics = {
        'LightGBM':            compute_metrics(y_test, pred_model),
        'baseline_historical': compute_metrics(y_test, pred_hist),
        'baseline_linear':     compute_metrics(y_test, pred_lin),
    }

    # 相对提升
    base_mae = metrics['baseline_historical']['MAE_sec']
    model_mae = metrics['LightGBM']['MAE_sec']
    improve_pct = (base_mae - model_mae) / base_mae * 100
    base_lin_mae = metrics['baseline_linear']['MAE_sec']
    improve_vs_lin_pct = (base_lin_mae - model_mae) / base_lin_mae * 100

    print("\n========== 评估 ==========")
    for name, m in metrics.items():
        print(f"  {name:22s} | MAE={m['MAE_sec']:.1f}s  "
              f"RMSE={m['RMSE_sec']:.1f}s  MAPE={m['MAPE_pct']:.1f}%")
    print(f"\n  相对历史均值基线 MAE 提升: {improve_pct:.1f}%  (目标 >= 20%)")
    print(f"  相对线性外推基线 MAE 提升: {improve_vs_lin_pct:.1f}%")

    # Step 7: 误差分析
    by_hour, by_speed, by_total = error_analysis(
        meta_test, y_test, pred_model, out_dir)

    print("\n========== 误差按出发小时 ==========")
    print(by_hour.to_string(index=False))
    print("\n========== 误差按前缀平均速度 ==========")
    print(by_speed.to_string(index=False))
    print("\n========== 误差按总时长 ==========")
    print(by_total.to_string(index=False))

    # Step 8: 保存指标
    with open(os.path.join(out_dir, 'task4_summary.json'), 'w') as f:
        json.dump({
            'config': {
                'n_sample': n_sample,
                'n_train': len(df_train),
                'n_test': len(df_test),
                'prefix_ratio': 'random [0.2, 0.8]',
                'features': FEATURE_NAMES,
                'model': 'LightGBM' if HAS_LGB else 'GradientBoostingRegressor',
                'note': ('Target = total_duration_sec. Prefix_ratio is '
                         'randomized per sample in [0.2, 0.8]. '
                         'hour_weekday_avg_dur is computed from train split '
                         'only and reused at test time to avoid leakage.'),
            },
            'metrics': metrics,
            'improvement_vs_historical_baseline_pct': round(improve_pct, 2),
            'improvement_vs_linear_baseline_pct':     round(improve_vs_lin_pct, 2),
            'fit_time_sec': round(fit_time, 2),
        }, f, indent=2, ensure_ascii=False)

    # Step 9: 可视化
    plot_metric_comparison(metrics,
                           os.path.join(fig_dir, 'task4_metrics_comparison.png'))
    plot_error_analysis(by_hour, by_speed, by_total,
                        os.path.join(fig_dir, 'task4_error_analysis.png'))
    plot_pred_vs_true(y_test, pred_model,
                      os.path.join(fig_dir, 'task4_pred_vs_true.png'))
    plot_feature_importance(model, FEATURE_NAMES,
                            os.path.join(fig_dir, 'task4_feature_importance.png'))

    print("\n[main] 任务 4 完成。")
    return metrics


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--out', default='./results')
    p.add_argument('--fig', default='./figures')
    p.add_argument('--n_sample', type=int, default=60_000)
    p.add_argument('--prefix_ratio', type=float, default=0.5)
    args = p.parse_args()
    main(args.csv, args.out, args.fig,
         n_sample=args.n_sample, prefix_ratio=args.prefix_ratio)
