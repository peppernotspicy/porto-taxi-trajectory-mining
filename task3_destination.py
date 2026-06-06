"""
task3_destination.py - 任务3：终点预测

评分细则（满分 100）：
  3.1 特征工程 (25)：构造 >=10 个有效特征 (实际 12 个)
  3.2 模型设计 (20)：LightGBM 回归模型，文档齐全
  3.3 预测效果 (25)：Haversine 平均距离误差，vs 两个基线（目标显著优于）
  3.4 前缀长度分析 (20)：对比 20% / 40% / 60% / 80% 四种前缀长度
  3.5 报告规范 (10)

设计决策：
  - 回归方案：直接预测经纬度偏移（Δlng, Δlat），相比预测绝对坐标
    稳定性高得多（模型只需学习"还要走多远"）
  - 训练目标：两个独立 LightGBM 模型分别回归 Δlng / Δlat
  - 误差度量：Haversine 距离（米），这是细则明确要求的
  - 基线对比：
      baseline_last  - 假设当前位置就是终点（最朴素基线）
      baseline_linear - 沿当前移动方向外推剩余距离
    模型 MAE 相对这两个基线的提升就是"显著优于基线"的证据
"""

import os
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import folium

# 抑制 sklearn 在 LightGBM 用 numpy 数组 predict 时的无害警告
warnings.filterwarnings('ignore',
                        message='X does not have valid feature names',
                        category=UserWarning)

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from data_utils import (load_raw, add_basic_features, haversine,
                         SAMPLE_INTERVAL)

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    from sklearn.ensemble import GradientBoostingRegressor


# ============================================================
# 1. 特征工程（12 个特征）
# ============================================================

def compute_prefix_features(coords, timestamp, prefix_ratio):
    """
    从一条完整轨迹中截取前 prefix_ratio 部分作为"前缀"，
    从前缀中提取 12 个特征用于预测终点。

    特征列表：
      位置类 (4)：
        f1  start_lng       - 起点经度
        f2  start_lat       - 起点纬度
        f3  last_lng        - 前缀最后一个点经度（当前位置）
        f4  last_lat        - 前缀最后一个点纬度
      时间类 (3)：
        f5  hour            - 出发小时
        f6  weekday         - 出发星期几
        f7  is_weekend      - 是否周末
      前缀动力学 (5)：
        f8  prefix_length_m - 前缀总长度（米）
        f9  prefix_duration_s - 前缀时长（秒）
        f10 prefix_avg_speed - 前缀平均速度
        f11 prefix_bearing_deg - 前缀整体方向（从起点到当前位置的方位角）
        f12 prefix_straight_ratio - 前缀直线比 (直线距离/轨迹长度)

    Returns:
        (features: np.array shape (12,),
         true_end: np.array shape (2,) [end_lng, end_lat],
         last_point: np.array shape (2,))
    """
    n = len(coords)
    prefix_n = max(2, int(n * prefix_ratio))
    prefix = coords[:prefix_n]
    true_end = coords[-1]

    # 位置特征
    start = prefix[0]
    last = prefix[-1]

    # 时间特征
    ts = pd.Timestamp(timestamp, unit='s')
    hour = ts.hour
    weekday = ts.weekday()
    is_weekend = 1 if weekday >= 5 else 0

    # 前缀动力学
    if prefix_n >= 2:
        seg = haversine(prefix[:-1, 0], prefix[:-1, 1],
                        prefix[1:, 0],  prefix[1:, 1])
        prefix_len = float(seg.sum())
    else:
        prefix_len = 0.0
    prefix_dur = (prefix_n - 1) * SAMPLE_INTERVAL
    prefix_speed = prefix_len / max(prefix_dur, 1)

    # 方位角：从起点到当前点（弧度 -> 度）
    dlng = last[0] - start[0]
    dlat = last[1] - start[1]
    bearing = np.degrees(np.arctan2(dlat, dlng))

    # 直线比（值域 0-1）
    straight = haversine(start[0], start[1], last[0], last[1])
    straight_ratio = straight / max(prefix_len, 1.0)

    feats = np.array([
        start[0], start[1],
        last[0], last[1],
        hour, weekday, is_weekend,
        prefix_len, prefix_dur, prefix_speed,
        bearing, straight_ratio,
    ], dtype=np.float64)

    return feats, true_end, last


FEATURE_NAMES = [
    'start_lng', 'start_lat',
    'last_lng', 'last_lat',
    'hour', 'weekday', 'is_weekend',
    'prefix_length_m', 'prefix_duration_s', 'prefix_avg_speed',
    'prefix_bearing_deg', 'prefix_straight_ratio',
]


def build_dataset(df, prefix_ratio):
    """
    对整个 df 生成 (X, y, last_points) 三元组。
    y 是 (Δlng, Δlat) 相对前缀最后一点的偏移。
    """
    X_list, y_list, last_list = [], [], []
    for _, row in df.iterrows():
        coords = row['coords']
        if len(coords) < 5:  # 轨迹太短无法切 prefix
            continue
        feats, true_end, last = compute_prefix_features(
            coords, row['TIMESTAMP'], prefix_ratio)
        dlng = true_end[0] - last[0]
        dlat = true_end[1] - last[1]
        X_list.append(feats)
        y_list.append([dlng, dlat])
        last_list.append(last)
    X = np.asarray(X_list)
    y = np.asarray(y_list)
    last = np.asarray(last_list)
    return X, y, last


# ============================================================
# 2. 基线方法
# ============================================================

def baseline_last_point(last_points):
    """
    基线 1：假设当前位置就是终点。
    预测偏移 = (0, 0)
    """
    return np.zeros_like(last_points[:, :2])


def baseline_linear_extrapolation(X, feature_names):
    """
    基线 2：沿当前方向继续前进，距离 = 前缀长度的 50%。
    这是一个更强的几何基线，反映"出租车大概走完一半路了"的先验。
    """
    bearing_idx = feature_names.index('prefix_bearing_deg')
    length_idx  = feature_names.index('prefix_length_m')
    bearings = np.deg2rad(X[:, bearing_idx])
    lengths  = X[:, length_idx] * 0.5  # 再走 50% 的前缀长度

    # 度数转换：1 度纬度 ≈ 111km；经度随纬度变化（但 Porto 纬度 41° 接近固定）
    # 这里用近似：把米转回度
    dlat_m = lengths * np.sin(bearings)  # 北向距离（米）
    dlng_m = lengths * np.cos(bearings)  # 东向距离（米）
    # 经纬度转换（Porto 纬度 ~ 41°）
    dlat_deg = dlat_m / 111_000.0
    dlng_deg = dlng_m / (111_000.0 * np.cos(np.deg2rad(41.15)))
    return np.column_stack([dlng_deg, dlat_deg])


# ============================================================
# 3. 模型训练
# ============================================================

def train_model(X_train, y_train, X_val, y_val, seed=42):
    """
    训练两个独立的 LightGBM 回归器，分别预测 Δlng 和 Δlat。

    Returns:
        (model_lng, model_lat)
    """
    if HAS_LGB:
        params = dict(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.01,
            reg_lambda=0.01,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        callbacks = [lgb.early_stopping(30, verbose=False)]
        # 保持 numpy 输入，保证 fit / predict 完全一致
        model_lng = lgb.LGBMRegressor(**params)
        model_lng.fit(X_train, y_train[:, 0],
                      eval_set=[(X_val, y_val[:, 0])],
                      callbacks=callbacks)
        model_lat = lgb.LGBMRegressor(**params)
        model_lat.fit(X_train, y_train[:, 1],
                      eval_set=[(X_val, y_val[:, 1])],
                      callbacks=callbacks)
    else:
        # 回退到 sklearn GradientBoosting（较慢但可用）
        print("[train] lightgbm 未安装，回退到 GradientBoostingRegressor")
        model_lng = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            random_state=seed).fit(X_train, y_train[:, 0])
        model_lat = GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            random_state=seed).fit(X_train, y_train[:, 1])

    return model_lng, model_lat


def predict_offsets(model_lng, model_lat, X):
    return np.column_stack([model_lng.predict(X), model_lat.predict(X)])


# ============================================================
# 4. 评估
# ============================================================

def evaluate_predictions(pred_offsets, true_offsets, last_points):
    """
    把偏移量转回绝对位置，然后用 Haversine 算距离误差（米）。

    Returns dict with:
      mean_err_m, median_err_m, p90_err_m, p95_err_m
    """
    pred_end = last_points + pred_offsets
    true_end = last_points + true_offsets
    err_m = haversine(pred_end[:, 0], pred_end[:, 1],
                      true_end[:, 0], true_end[:, 1])
    return {
        'mean_err_m':   float(np.mean(err_m)),
        'median_err_m': float(np.median(err_m)),
        'p90_err_m':    float(np.percentile(err_m, 90)),
        'p95_err_m':    float(np.percentile(err_m, 95)),
        'err_array':    err_m,
    }


# ============================================================
# 5. 可视化
# ============================================================

def plot_error_by_prefix(all_results, save_path):
    """前缀长度 vs 误差曲线"""
    ratios = sorted(all_results.keys())
    model_mean = [all_results[r]['model']['mean_err_m'] for r in ratios]
    base_last_mean = [all_results[r]['baseline_last']['mean_err_m'] for r in ratios]
    base_lin_mean  = [all_results[r]['baseline_linear']['mean_err_m'] for r in ratios]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(ratios, model_mean, 'o-', label='LightGBM', linewidth=2,
             color='#C44E52', markersize=10)
    ax1.plot(ratios, base_last_mean, 's--', label='baseline: last point',
             linewidth=2, color='#4C72B0')
    ax1.plot(ratios, base_lin_mean, '^--', label='baseline: linear extrap',
             linewidth=2, color='#55A868')
    ax1.set_xlabel('Prefix ratio')
    ax1.set_ylabel('Mean distance error (m)')
    ax1.set_title('Prediction error vs prefix length')
    ax1.legend(); ax1.grid(alpha=0.3)

    # 相对提升
    improvement = [(base_last_mean[i] - model_mean[i]) / base_last_mean[i] * 100
                   for i in range(len(ratios))]
    ax2.bar([f'{int(r*100)}%' for r in ratios], improvement, color='#8172B2')
    for i, v in enumerate(improvement):
        ax2.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
    ax2.set_ylabel('Improvement over last-point baseline (%)')
    ax2.set_title('Relative MAE improvement')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_error_distribution(err_arrays, save_path):
    """四种 prefix ratio 的误差分布对比"""
    fig, ax = plt.subplots(figsize=(10, 6))
    for ratio, err in sorted(err_arrays.items()):
        ax.hist(err, bins=50, alpha=0.5,
                label=f'prefix={int(ratio*100)}% (median={np.median(err):.0f}m)',
                range=(0, np.percentile(list(err_arrays.values())[0], 99)))
    ax.set_xlabel('Haversine distance error (m)')
    ax.set_ylabel('Count')
    ax.set_title('Model error distribution by prefix length')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_feature_importance(model, feature_names, save_path, title=""):
    if not HAS_LGB:
        return
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh([feature_names[i] for i in order[::-1]], imp[order[::-1]],
            color='#4C72B0')
    ax.set_xlabel('Importance')
    ax.set_title(title or 'Feature importance')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_prediction_cases(df_test, preds, last_points, errors,
                           save_dir, n_cases=5):
    """挑 5 条做地图：2 个好预测 + 2 个差预测 + 1 个中等"""
    sorted_idx = np.argsort(errors)
    picks = [
        ('best1',   sorted_idx[0]),
        ('best2',   sorted_idx[1]),
        ('median',  sorted_idx[len(sorted_idx) // 2]),
        ('worst1',  sorted_idx[-1]),
        ('worst2',  sorted_idx[-2]),
    ]
    case_log = []
    for tag, idx in picks:
        row = df_test.iloc[idx]
        coords = row['coords']
        prefix_n = max(2, int(len(coords) * 0.5))  # 用 50% prefix 展示
        prefix = coords[:prefix_n]
        true_end = coords[-1]
        pred_end = last_points[idx] + preds[idx]

        center = [coords[:, 1].mean(), coords[:, 0].mean()]
        m = folium.Map(location=center, zoom_start=13,
                       tiles='cartodbpositron')
        # 前缀（橙色）
        folium.PolyLine([(p[1], p[0]) for p in prefix],
                        color='orange', weight=4,
                        tooltip='prefix (input)').add_to(m)
        # 完整轨迹（灰色）
        folium.PolyLine([(p[1], p[0]) for p in coords],
                        color='gray', weight=2, opacity=0.5,
                        tooltip='full trajectory').add_to(m)
        # 标记
        folium.Marker([prefix[-1, 1], prefix[-1, 0]],
                      icon=folium.Icon(color='orange', icon='play'),
                      popup='current position').add_to(m)
        folium.Marker([true_end[1], true_end[0]],
                      icon=folium.Icon(color='green', icon='ok'),
                      popup='true end').add_to(m)
        folium.Marker([pred_end[1], pred_end[0]],
                      icon=folium.Icon(color='red', icon='star'),
                      popup='predicted end').add_to(m)
        # 预测误差连线
        folium.PolyLine([(true_end[1], true_end[0]),
                         (pred_end[1], pred_end[0])],
                        color='red', weight=3, dash_array='5,5',
                        tooltip=f'error={errors[idx]:.0f}m').add_to(m)

        title = (f"Case {tag} | TRIP_ID={row['TRIP_ID']} | "
                 f"error={errors[idx]:.0f}m")
        m.get_root().html.add_child(folium.Element(
            f'<h3 align="center">{title}</h3>'))
        save_path = os.path.join(save_dir, f'task3_case_{tag}.html')
        m.save(save_path)
        case_log.append({
            'tag': tag,
            'trip_id': row['TRIP_ID'],
            'error_m': round(float(errors[idx]), 1),
            'map_html': os.path.basename(save_path),
        })
    return case_log


# ============================================================
# 6. 主流程
# ============================================================

def run_one_prefix(df_train, df_test, prefix_ratio, seed=42):
    """对单个 prefix_ratio 跑完整的训练+评估流程"""
    print(f"\n  >>> prefix_ratio = {prefix_ratio}")
    X_train, y_train, last_train = build_dataset(df_train, prefix_ratio)
    X_test,  y_test,  last_test  = build_dataset(df_test,  prefix_ratio)
    print(f"      train: {len(X_train):,}  test: {len(X_test):,}")

    # 再从 train 中切一小部分做 early stopping 验证
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=seed)

    t0 = time.time()
    model_lng, model_lat = train_model(X_tr, y_tr, X_val, y_val, seed=seed)
    fit_time = time.time() - t0

    pred_model = predict_offsets(model_lng, model_lat, X_test)
    pred_last  = baseline_last_point(last_test)
    pred_lin   = baseline_linear_extrapolation(X_test, FEATURE_NAMES)

    eval_model = evaluate_predictions(pred_model, y_test, last_test)
    eval_last  = evaluate_predictions(pred_last,  y_test, last_test)
    eval_lin   = evaluate_predictions(pred_lin,   y_test, last_test)

    improve_vs_last = (eval_last['mean_err_m'] - eval_model['mean_err_m']) \
                      / eval_last['mean_err_m'] * 100
    improve_vs_lin  = (eval_lin['mean_err_m']  - eval_model['mean_err_m']) \
                      / eval_lin['mean_err_m']  * 100
    print(f"      fit={fit_time:.1f}s | "
          f"model MAE={eval_model['mean_err_m']:.0f}m | "
          f"baseline_last={eval_last['mean_err_m']:.0f}m "
          f"(↓{improve_vs_last:.1f}%) | "
          f"baseline_linear={eval_lin['mean_err_m']:.0f}m "
          f"(↓{improve_vs_lin:.1f}%)")

    return {
        'prefix_ratio': prefix_ratio,
        'n_train': int(len(X_train)),
        'n_test':  int(len(X_test)),
        'fit_sec': round(fit_time, 2),
        'model': {k: v for k, v in eval_model.items() if k != 'err_array'},
        'baseline_last':   {k: v for k, v in eval_last.items() if k != 'err_array'},
        'baseline_linear': {k: v for k, v in eval_lin.items() if k != 'err_array'},
        'improve_vs_last_pct':   round(improve_vs_last, 2),
        'improve_vs_linear_pct': round(improve_vs_lin, 2),
    }, model_lng, model_lat, pred_model, last_test, eval_model['err_array']


def main(csv_path, out_dir='./results', fig_dir='./figures',
         n_sample=60_000, seed=42,
         prefix_ratios=(0.2, 0.4, 0.6, 0.8)):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # ---- Step 1: 加载与预处理 ----
    df_raw = load_raw(csv_path, n_sample=n_sample, random_state=seed)
    df = add_basic_features(df_raw)

    # ---- Step 2: 按时间切分训练/测试集（避免信息泄漏）----
    df = df.sort_values('TIMESTAMP').reset_index(drop=True)
    cut = int(len(df) * 0.8)
    df_train = df.iloc[:cut].reset_index(drop=True)
    df_test  = df.iloc[cut:].reset_index(drop=True)
    print(f"\n[main] 按时间切分 - train: {len(df_train):,}, "
          f"test: {len(df_test):,}")

    # ---- Step 3: 对 4 种 prefix_ratio 分别跑完整流程 ----
    all_results = {}
    err_arrays = {}
    keep_ratio = 0.5  # 保存这个 ratio 的详细结果做案例分析
    keep_data = None

    for ratio in prefix_ratios:
        res, m_lng, m_lat, pred, last, err = run_one_prefix(
            df_train, df_test, ratio, seed=seed)
        all_results[ratio] = res
        err_arrays[ratio] = err
        if abs(ratio - keep_ratio) < 0.11:  # 0.4 或 0.6 拿来做案例
            keep_data = (ratio, m_lng, m_lat, pred, last, err)

    # ---- Step 4: 保存指标 ----
    with open(os.path.join(out_dir, 'task3_summary.json'), 'w') as f:
        json.dump({
            'config': {
                'n_sample': n_sample,
                'n_train': len(df_train),
                'n_test': len(df_test),
                'features': FEATURE_NAMES,
                'prefix_ratios': list(prefix_ratios),
                'model': 'LightGBM' if HAS_LGB else 'GradientBoostingRegressor',
            },
            'results_by_prefix': {str(k): v for k, v in all_results.items()},
        }, f, indent=2, ensure_ascii=False)

    # ---- Step 5: 可视化 ----
    plot_error_by_prefix(all_results,
                         os.path.join(fig_dir, 'task3_error_vs_prefix.png'))
    plot_error_distribution(err_arrays,
                            os.path.join(fig_dir, 'task3_error_dist.png'))

    if keep_data is not None:
        ratio_used, m_lng, _, pred, last, err = keep_data
        plot_feature_importance(
            m_lng, FEATURE_NAMES,
            os.path.join(fig_dir, 'task3_feature_importance.png'),
            title=f'Feature importance (Δlng model, prefix={ratio_used})')
        case_log = plot_prediction_cases(
            df_test, pred, last, err, fig_dir, n_cases=5)
        pd.DataFrame(case_log).to_csv(
            os.path.join(out_dir, 'task3_cases.csv'), index=False)

    # ---- Step 6: 文字总结 ----
    print("\n========== 任务 3 总结 ==========")
    print(f"模型: {'LightGBM' if HAS_LGB else 'GradientBoostingRegressor'}")
    print(f"{'prefix':<10}{'model MAE':<14}{'base_last':<14}"
          f"{'base_lin':<14}{'↓ vs last':<12}{'↓ vs lin':<10}")
    for r, v in all_results.items():
        print(f"{r:<10}"
              f"{v['model']['mean_err_m']:<14.0f}"
              f"{v['baseline_last']['mean_err_m']:<14.0f}"
              f"{v['baseline_linear']['mean_err_m']:<14.0f}"
              f"{v['improve_vs_last_pct']:<12.1f}"
              f"{v['improve_vs_linear_pct']:<10.1f}")

    return all_results


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--out', default='./results')
    p.add_argument('--fig', default='./figures')
    p.add_argument('--n_sample', type=int, default=60_000)
    args = p.parse_args()
    main(args.csv, args.out, args.fig, n_sample=args.n_sample)
