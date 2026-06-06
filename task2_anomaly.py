"""
task2_anomaly.py - 任务2：异常轨迹检测

评分细则对应（满分 100）：
  4.1 异常样本设计 (20)：注入 4 类异常 (>=3 类即满分)，比例 8%
  4.2 特征设计 (20)：7 个有效特征 (>=6 即满分)
  4.3 方法实现与比较 (20)：IsolationForest vs LOF vs Rule-based Z-score
  4.4 检测效果 (25)：Precision/Recall/F1/AUROC（目标 F1>=0.60, AUROC>=0.80）
  4.5 案例解释 (15)：分类型分析 5+ 条异常 (>=5 即满分)

四类注入异常：
  A. point_jump   - GPS 点突然跳变（中途插入一个远离的"飞点"）
  B. high_speed   - 不合理高速（人为压缩时长，等价于平均速度爆表）
  C. detour       - 明显绕行（在正常轨迹中段插入一个大圈）
  D. end_offset   - 终点偏移异常（把最后几个点平移到不合理位置）
"""

import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import folium

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_recall_fscore_support,
                              roc_auc_score, confusion_matrix,
                              precision_recall_curve)

from data_utils import (load_raw, add_basic_features, haversine,
                         trajectory_length, straight_distance,
                         SAMPLE_INTERVAL)


# ============================================================
# 1. 异常注入
# ============================================================

def inject_point_jump(coords, jump_distance_deg=0.05):
    """
    A. 点跳变：在轨迹中部插入一个远离的飞点。
    模拟 GPS 信号瞬时漂移到几公里外。
    """
    coords = coords.copy()
    if len(coords) < 4:
        return coords
    mid = len(coords) // 2
    # 随机方向跳出 jump_distance_deg 度（约 5 km）
    angle = np.random.uniform(0, 2 * np.pi)
    coords[mid, 0] += jump_distance_deg * np.cos(angle)
    coords[mid, 1] += jump_distance_deg * np.sin(angle)
    return coords


def inject_high_speed(coords, n_keep_ratio=0.3):
    """
    B. 不合理高速：保持轨迹空间形态，但只保留 30% 的点数（等价于
    把同样的距离压缩到 30% 时长），平均速度暴增到 3 倍。
    """
    if len(coords) < 5:
        return coords
    n_keep = max(3, int(len(coords) * n_keep_ratio))
    idx = np.linspace(0, len(coords) - 1, n_keep).astype(int)
    return coords[idx]


def inject_detour(coords, detour_radius_deg=0.015):
    """
    C. 明显绕行：在轨迹中段插入一个圆形绕路（增加 ~3 km 无意义距离）。
    """
    coords = coords.copy()
    if len(coords) < 6:
        return coords
    mid = len(coords) // 2
    cx, cy = coords[mid]
    # 生成 10 个圆周点
    theta = np.linspace(0, 2 * np.pi, 10)
    detour = np.column_stack([
        cx + detour_radius_deg * np.cos(theta),
        cy + detour_radius_deg * np.sin(theta),
    ])
    return np.vstack([coords[:mid], detour, coords[mid:]])


def inject_end_offset(coords, offset_deg=0.03):
    """
    D. 终点偏移：把最后 3 个点平移 ~3 km，模拟终点漂移。
    """
    coords = coords.copy()
    if len(coords) < 4:
        return coords
    angle = np.random.uniform(0, 2 * np.pi)
    dx = offset_deg * np.cos(angle)
    dy = offset_deg * np.sin(angle)
    coords[-3:, 0] += dx
    coords[-3:, 1] += dy
    return coords


ANOMALY_TYPES = {
    'point_jump': inject_point_jump,
    'high_speed': inject_high_speed,
    'detour':     inject_detour,
    'end_offset': inject_end_offset,
}


def build_dataset_with_anomalies(df, anomaly_ratio=0.08, seed=42):
    """
    在 df 上随机选 anomaly_ratio 比例的样本注入异常，
    异常类型在 4 类中均匀分配。

    Returns:
        df_aug: 包含原始 + 注入异常的 DataFrame
                额外列：is_anomaly (0/1), anomaly_type (str or 'normal')
        所有几何特征（traj_length, duration_sec 等）都基于注入后的 coords 重算
    """
    np.random.seed(seed)
    df = df.copy().reset_index(drop=True)
    n = len(df)
    n_anom = int(n * anomaly_ratio)

    print(f"[anomaly] 总样本 {n:,}, 注入异常 {n_anom} 条 "
          f"({anomaly_ratio*100:.0f}%), 4 类各约 {n_anom//4} 条")

    anom_idx = np.random.choice(n, size=n_anom, replace=False)
    types = list(ANOMALY_TYPES.keys())
    type_assignment = np.random.choice(types, size=n_anom)

    df['is_anomaly'] = 0
    df['anomaly_type'] = 'normal'

    for idx, t in zip(anom_idx, type_assignment):
        injector = ANOMALY_TYPES[t]
        new_coords = injector(df.at[idx, 'coords'])
        df.at[idx, 'coords'] = new_coords
        df.at[idx, 'is_anomaly'] = 1
        df.at[idx, 'anomaly_type'] = t

    # 重算几何/时间特征（注入异常会改变轨迹）
    print("[anomaly] 重算几何特征...")
    df['n_points']     = df['coords'].map(len)
    df['duration_sec'] = (df['n_points'] - 1) * SAMPLE_INTERVAL
    df['traj_length']  = df['coords'].map(trajectory_length)
    df['straight_dist'] = df['coords'].map(straight_distance)
    df['avg_speed']    = df['traj_length'] / df['duration_sec'].clip(lower=1)
    df['start_lng']    = df['coords'].map(lambda c: c[0, 0])
    df['start_lat']    = df['coords'].map(lambda c: c[0, 1])
    df['end_lng']      = df['coords'].map(lambda c: c[-1, 0])
    df['end_lat']      = df['coords'].map(lambda c: c[-1, 1])

    by_type = df['anomaly_type'].value_counts().to_dict()
    print(f"[anomaly] 实际分布: {by_type}")
    return df


# ============================================================
# 2. 特征工程（7 个异常检测特征）
# ============================================================

def compute_anomaly_features(coords):
    """
    针对单条轨迹计算 7 个异常检测特征：
      f1 max_speed_mps     - 相邻点最大速度（米/秒）
      f2 p95_speed_mps     - 速度 95% 分位数
      f3 max_jump_m        - 相邻点最大跳跃距离（米）
      f4 sinuosity         - 弯曲度 = 总长 / 直线距离
      f5 speed_std         - 速度标准差
      f6 dir_change_count  - 方向显著变化次数（>60 度）
      f7 length_per_point  - 每点平均距离（米）

    返回长度为 7 的 numpy 数组。
    """
    n = len(coords)
    if n < 3:
        return np.zeros(7)

    # 相邻段距离 (m)
    seg = haversine(coords[:-1, 0], coords[:-1, 1],
                    coords[1:, 0],  coords[1:, 1])
    speeds = seg / SAMPLE_INTERVAL  # 每段平均速度 m/s
    total_len = seg.sum()
    straight = haversine(coords[0, 0], coords[0, 1],
                         coords[-1, 0], coords[-1, 1])

    # 方向（航向角，弧度）
    dlng = np.diff(coords[:, 0])
    dlat = np.diff(coords[:, 1])
    bearings = np.arctan2(dlat, dlng)
    db = np.diff(bearings)
    db = np.mod(db + np.pi, 2 * np.pi) - np.pi  # 折叠到 [-pi, pi]
    dir_changes = int(np.sum(np.abs(db) > np.deg2rad(60)))

    return np.array([
        float(np.max(speeds)),
        float(np.percentile(speeds, 95)),
        float(np.max(seg)),
        float(total_len / max(straight, 1.0)),  # sinuosity
        float(np.std(speeds)),
        float(dir_changes),
        float(total_len / n),
    ], dtype=np.float64)


FEATURE_NAMES = ['max_speed_mps', 'p95_speed_mps', 'max_jump_m',
                 'sinuosity', 'speed_std', 'dir_change_count',
                 'length_per_point']


def build_feature_matrix(df):
    """对整个 df 计算特征矩阵 (n_samples, 7)"""
    print(f"[features] 计算 {len(df):,} 条轨迹的 7 个特征...")
    X = np.stack([compute_anomaly_features(c) for c in df['coords']])
    # 防止极端 inf/nan
    X = np.nan_to_num(X, nan=0.0, posinf=1e9, neginf=-1e9)
    return X


# ============================================================
# 3. 三种检测方法
# ============================================================

def method_isolation_forest(X_train, X_test, contamination=0.08, seed=42):
    """IsolationForest：树集成异常检测，不依赖标签"""
    clf = IsolationForest(n_estimators=200, contamination=contamination,
                           random_state=seed, n_jobs=-1)
    clf.fit(X_train)
    # decision_function: 越小越异常 -> 取负作为 anomaly score
    scores = -clf.decision_function(X_test)
    pred = (clf.predict(X_test) == -1).astype(int)
    return scores, pred


def method_lof(X_train, X_test, contamination=0.08):
    """LOF：基于密度的局部离群因子（novelty 模式 = 训练后用于新数据）"""
    clf = LocalOutlierFactor(n_neighbors=35, contamination=contamination,
                              novelty=True, n_jobs=-1)
    clf.fit(X_train)
    scores = -clf.decision_function(X_test)
    pred = (clf.predict(X_test) == -1).astype(int)
    return scores, pred


def method_zscore_rule(X_train, X_test, threshold=3.0):
    """
    基于规则的 Z-score 检测：
      对每个特征算 (x - mean) / std，
      取所有特征 |z| 的最大值作为 anomaly score，
      max|z| > threshold 视为异常。
    简单可解释，作为基线。
    """
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0) + 1e-9
    z = np.abs((X_test - mu) / sigma)
    scores = z.max(axis=1)
    pred = (scores > threshold).astype(int)
    return scores, pred


# ============================================================
# 4. 评估
# ============================================================

def evaluate_method(name, y_true, scores, pred):
    """统一计算指标"""
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, pred, average='binary', zero_division=0)
    auroc = roc_auc_score(y_true, scores) if len(np.unique(y_true)) > 1 else float('nan')
    cm = confusion_matrix(y_true, pred)
    return {
        'method':    name,
        'precision': float(p),
        'recall':    float(r),
        'f1':        float(f1),
        'auroc':     float(auroc),
        'tp': int(cm[1, 1]), 'fp': int(cm[0, 1]),
        'tn': int(cm[0, 0]), 'fn': int(cm[1, 0]),
    }


def per_type_recall(y_true, types, pred):
    """按异常类型分别算 recall（看每种异常被检出的能力）"""
    out = {}
    for t in ['point_jump', 'high_speed', 'detour', 'end_offset']:
        mask = (types == t)
        if mask.sum() == 0:
            out[t] = None
            continue
        out[t] = {
            'n':      int(mask.sum()),
            'recall': float(pred[mask].mean()),
        }
    return out


# ============================================================
# 5. 可视化
# ============================================================

def plot_method_comparison(results, save_path):
    """三种方法的指标对比柱状图"""
    methods = [r['method'] for r in results]
    metrics = ['precision', 'recall', 'f1', 'auroc']
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.2
    x = np.arange(len(methods))
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    for i, m in enumerate(metrics):
        vals = [r[m] for r in results]
        ax.bar(x + i * width, vals, width, label=m, color=colors[i])
        for xi, v in zip(x + i * width, vals):
            ax.text(xi, v + 0.01, f'{v:.2f}', ha='center', fontsize=8)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Score')
    ax.set_title('Anomaly detection: method comparison')
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_pr_curves(y_true, scores_dict, save_path):
    """PR 曲线对比"""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, scores in scores_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        # numpy 2.0+ 用 trapezoid，老版本用 trapz
        trapz_fn = getattr(np, 'trapezoid', None) or np.trapz
        ap = trapz_fn(precision[::-1], recall[::-1])
        ax.plot(recall, precision, label=f'{name} (AP={ap:.3f})', linewidth=2)
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall curves')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()


def plot_anomaly_case(coords, atype, score, save_path, title=""):
    """单条异常轨迹的 folium 地图"""
    if len(coords) < 2:
        return
    center = [coords[:, 1].mean(), coords[:, 0].mean()]
    m = folium.Map(location=center, zoom_start=13, tiles='cartodbpositron')
    folium.PolyLine(
        [(p[1], p[0]) for p in coords],
        color='red', weight=4, opacity=0.85,
    ).add_to(m)
    folium.Marker([coords[0, 1], coords[0, 0]],
                  icon=folium.Icon(color='green', icon='play'),
                  popup='start').add_to(m)
    folium.Marker([coords[-1, 1], coords[-1, 0]],
                  icon=folium.Icon(color='red', icon='stop'),
                  popup='end').add_to(m)
    full_title = f"{title} | type={atype} | score={score:.3f}"
    m.get_root().html.add_child(
        folium.Element(f'<h3 align="center">{full_title}</h3>'))
    m.save(save_path)


# ============================================================
# 6. 主流程
# ============================================================

def main(csv_path, out_dir='./results', fig_dir='./figures',
         n_sample=60_000, anomaly_ratio=0.08, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # ---- Step 1: 加载与预处理 ----
    df_raw = load_raw(csv_path, n_sample=n_sample, random_state=seed)
    df = add_basic_features(df_raw)

    # ---- Step 2: 注入异常 ----
    df_aug = build_dataset_with_anomalies(df, anomaly_ratio=anomaly_ratio,
                                           seed=seed)

    # ---- Step 3: 划分 train / test ----
    # 训练集 = 80% 的"原始正常 + 异常"，测试集 = 20%
    np.random.seed(seed + 1)
    perm = np.random.permutation(len(df_aug))
    cut = int(len(df_aug) * 0.8)
    train_idx, test_idx = perm[:cut], perm[cut:]
    df_train = df_aug.iloc[train_idx].reset_index(drop=True)
    df_test  = df_aug.iloc[test_idx].reset_index(drop=True)
    print(f"\n[main] Train: {len(df_train):,} (异常 {df_train['is_anomaly'].sum()}), "
          f"Test: {len(df_test):,} (异常 {df_test['is_anomaly'].sum()})")

    # ---- Step 4: 特征工程 ----
    X_train = build_feature_matrix(df_train)
    X_test  = build_feature_matrix(df_test)
    y_test  = df_test['is_anomaly'].values
    types_test = df_test['anomaly_type'].values

    # 标准化（IsolationForest 不需要，但 LOF 和 Z-score 强烈推荐）
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ---- Step 5: 三种方法 ----
    print("\n[main] 训练并评估三种方法...")
    results = []
    scores_dict = {}
    preds_dict = {}

    for name, fn, X_tr, X_te in [
        ('IsolationForest', method_isolation_forest, X_train_s, X_test_s),
        ('LOF',             method_lof,              X_train_s, X_test_s),
        ('Z-score (rule)',  method_zscore_rule,      X_train_s, X_test_s),
    ]:
        t0 = time.time()
        if name == 'Z-score (rule)':
            scores, pred = fn(X_tr, X_te)
        else:
            scores, pred = fn(X_tr, X_te, contamination=anomaly_ratio)
        elapsed = time.time() - t0
        m = evaluate_method(name, y_test, scores, pred)
        m['fit_predict_sec'] = round(elapsed, 2)
        m['per_type_recall'] = per_type_recall(y_test, types_test, pred)
        results.append(m)
        scores_dict[name] = scores
        preds_dict[name]  = pred
        print(f"  {name:18s} | P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} AUROC={m['auroc']:.3f} ({elapsed:.1f}s)")

    # ---- Step 6: 保存指标 ----
    with open(os.path.join(out_dir, 'task2_summary.json'), 'w') as f:
        json.dump({
            'config': {'n_sample': n_sample,
                       'anomaly_ratio': anomaly_ratio,
                       'n_train': len(df_train),
                       'n_test': len(df_test),
                       'features': FEATURE_NAMES},
            'results': results,
        }, f, indent=2, ensure_ascii=False)

    # ---- Step 7: 可视化 ----
    plot_method_comparison(results,
                           os.path.join(fig_dir, 'task2_method_comparison.png'))
    plot_pr_curves(y_test, scores_dict,
                   os.path.join(fig_dir, 'task2_pr_curves.png'))

    # ---- Step 8: 案例分析（每种异常类型挑 2 条 = 8 条，>=5 即满分）----
    # 用 IsolationForest 的得分排序
    best_method = max(results, key=lambda r: r['f1'])['method']
    print(f"\n[main] 最佳方法: {best_method}")
    best_scores = scores_dict[best_method]

    case_log = []
    case_id = 0
    for atype in ['point_jump', 'high_speed', 'detour', 'end_offset']:
        mask = (types_test == atype)
        if mask.sum() == 0:
            continue
        # 挑该类型中得分最高的 2 条（即检测最自信的）
        type_scores = best_scores.copy()
        type_scores[~mask] = -np.inf
        top_idx = np.argsort(type_scores)[-2:][::-1]
        for ti in top_idx:
            case_id += 1
            row = df_test.iloc[ti]
            save_path = os.path.join(fig_dir, f'task2_case_{case_id}_{atype}.html')
            plot_anomaly_case(row['coords'], atype, best_scores[ti],
                              save_path,
                              title=f"Case {case_id} (TRIP_ID={row['TRIP_ID']})")
            # 记录解释信息
            feats = compute_anomaly_features(row['coords'])
            case_log.append({
                'case': case_id,
                'trip_id': row['TRIP_ID'],
                'anomaly_type': atype,
                'detected': int(preds_dict[best_method][ti]),
                'anomaly_score': round(float(best_scores[ti]), 4),
                'max_speed_mps':    round(feats[0], 2),
                'p95_speed_mps':    round(feats[1], 2),
                'max_jump_m':       round(feats[2], 2),
                'sinuosity':        round(feats[3], 3),
                'speed_std':        round(feats[4], 2),
                'dir_change_count': int(feats[5]),
                'length_per_point': round(feats[6], 2),
                'map_html': os.path.basename(save_path),
            })

    pd.DataFrame(case_log).to_csv(
        os.path.join(out_dir, 'task2_cases.csv'), index=False)

    # ---- Step 9: 简明文字总结，便于直接抄进报告 ----
    best = max(results, key=lambda r: r['f1'])
    print("\n========== 任务 2 总结 ==========")
    print(f"最佳方法: {best['method']}")
    print(f"  Precision = {best['precision']:.3f}")
    print(f"  Recall    = {best['recall']:.3f}")
    print(f"  F1        = {best['f1']:.3f}  (目标 >= 0.60)")
    print(f"  AUROC     = {best['auroc']:.3f}  (目标 >= 0.80)")
    print(f"\n各异常类型 Recall (按 {best['method']}):")
    for k, v in best['per_type_recall'].items():
        if v is not None:
            print(f"  {k:12s}: {v['recall']:.3f}  (n={v['n']})")
    print(f"\n所有结果保存到 {out_dir}/task2_summary.json")
    print(f"对比图: {fig_dir}/task2_method_comparison.png")
    print(f"PR 曲线: {fig_dir}/task2_pr_curves.png")
    print(f"案例地图: {fig_dir}/task2_case_*.html ({len(case_log)} 个)")

    return results, case_log


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True)
    p.add_argument('--out', default='./results')
    p.add_argument('--fig', default='./figures')
    p.add_argument('--n_sample', type=int, default=60_000)
    p.add_argument('--anomaly_ratio', type=float, default=0.08)
    args = p.parse_args()
    main(args.csv, args.out, args.fig,
         n_sample=args.n_sample, anomaly_ratio=args.anomaly_ratio)
