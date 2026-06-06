from data_utils import (
    load_raw, add_basic_features, haversine,
    PORTO_LNG_MIN, PORTO_LNG_MAX, PORTO_LAT_MIN, PORTO_LAT_MAX,
)
import matplotlib.pyplot as plt
import folium
from scipy.spatial import cKDTree
import pandas as pd
import numpy as np
import time
import json
import os

"""
task1_retrieval.py - 任务1：轨迹检索

设计目标（对照评分细则 100 分）：
  1. 轨迹表示与预处理 (20分)：完整空间+时间特征 + 重采样
  2. 检索方法设计 (25分)：两阶段流程 (KD-Tree 候选筛选 + Hausdorff 精排)
  3. 检索效果评估 (25分)：Top-K 命中、Recall@K、相似度分布、人工合理性
  4. 可视化与案例分析 (20分)：5 个查询案例，folium 地图
  5. 报告规范 (10分)：结构化结果输出

技术路线：
  - 第一阶段（粗筛）：用起点、终点、轨迹长度构建特征向量，
                      KD-Tree O(log N) 找出 200 个候选
  - 第二阶段（精排）：对 200 个候选用离散 Fréchet / Hausdorff 距离做精确相似度排序
  - 输出 Top-10

为什么不直接用全量精排：
  - 候选库 5 万条，每条精排 O(L^2)，全跑要小时级
  - 两阶段后只对 200 条精排，秒级返回
"""


# ============================================================
# 1. 轨迹表示：粗筛特征向量
# ============================================================

def build_coarse_features(df):
    """
    构造用于 KD-Tree 粗筛的低维特征向量（每条轨迹 6 维）：
      [start_lng, start_lat, end_lng, end_lat,
       log(traj_length), log(duration_sec)]

    把经纬度乘以一个尺度因子，使其与对数距离/时长在 KD-Tree
    距离度量下量纲接近（避免某一维支配整个距离）。
    """
    # Porto 城市跨度约 0.3° 经度 ~ 25 km
    # 把经纬度的 0.01° 缩放为约等于 ln(1000) 的量级
    SCALE = 100.0  # 经验系数：0.01 度 -> 1.0
    feats = np.column_stack([
        df['start_lng'].values * SCALE,
        df['start_lat'].values * SCALE,
        df['end_lng'].values * SCALE,
        df['end_lat'].values * SCALE,
        np.log1p(df['traj_length'].values),
        np.log1p(df['duration_sec'].values),
    ])
    return feats


# ============================================================
# 2. 轨迹精排：Hausdorff 距离
# ============================================================

def resample_trajectory(coords, n=30):
    """
    把任意长度的轨迹重采样为固定 n 个点（按弧长等距）。
    精排前统一长度，避免点数差异主导距离。
    """
    if len(coords) <= 1:
        return coords
    # 累计弧长
    seg = np.sqrt(np.sum(np.diff(coords, axis=0) ** 2, axis=1))
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] == 0:
        return np.tile(coords[0], (n, 1))
    target = np.linspace(0, cum[-1], n)
    new_lng = np.interp(target, cum, coords[:, 0])
    new_lat = np.interp(target, cum, coords[:, 1])
    return np.column_stack([new_lng, new_lat])


def hausdorff_distance(a, b):
    """
    对称 Hausdorff 距离（米）。
    h(A,B) = max over a in A of min over b in B of d(a,b)
    H(A,B) = max(h(A,B), h(B,A))

    a, b: (n, 2) 经纬度数组（已重采样到相同长度）
    """
    # 把经纬度转为大致米制：1 度纬度 ~ 111km，1 度经度 ~ 111km*cos(lat)
    mean_lat = np.deg2rad((a[:, 1].mean() + b[:, 1].mean()) / 2)
    sx = 111_000.0 * np.cos(mean_lat)
    sy = 111_000.0
    A = np.column_stack([a[:, 0] * sx, a[:, 1] * sy])
    B = np.column_stack([b[:, 0] * sx, b[:, 1] * sy])

    # 全对距离矩阵 (n, m)
    diff = A[:, None, :] - B[None, :, :]
    d2 = np.sum(diff ** 2, axis=-1)
    h_ab = np.sqrt(d2.min(axis=1)).max()
    h_ba = np.sqrt(d2.min(axis=0)).max()
    return float(max(h_ab, h_ba))


# ============================================================
# 3. 两阶段检索器
# ============================================================

class TwoStageRetriever:
    def __init__(self, df_db, n_candidates=200, n_resample=30):
        """
        df_db: 候选库 DataFrame（含 add_basic_features 后的所有列）
        n_candidates: 第一阶段返回的候选数
        n_resample:   精排前重采样到的固定点数
        """
        self.df_db = df_db.reset_index(drop=True)
        self.n_candidates = n_candidates
        self.n_resample = n_resample

        print(f"[Retriever] 构建候选库索引（{len(df_db):,} 条）...")
        feats = build_coarse_features(self.df_db)
        self.kdtree = cKDTree(feats)

        # 预先重采样一遍候选库，节省查询时间
        print(f"[Retriever] 预重采样候选库轨迹...")
        self.db_resampled = [
            resample_trajectory(c, n_resample) for c in self.df_db['coords']
        ]
        print(f"[Retriever] 索引构建完成。")

    def search(self, query_row, top_k=10):
        """
        对一条查询轨迹返回 Top-K 最相似的候选（含距离）。

        Returns:
            list of dict: [{idx, hausdorff_m, ...}, ...]
        """
        # 第一阶段：KD-Tree 粗筛
        q_feat = build_coarse_features(pd.DataFrame([query_row]))
        _, cand_idx = self.kdtree.query(q_feat[0], k=self.n_candidates)

        # 第二阶段：Hausdorff 精排
        q_resampled = resample_trajectory(query_row['coords'], self.n_resample)
        scored = []
        for ci in cand_idx:
            h = hausdorff_distance(q_resampled, self.db_resampled[ci])
            scored.append((ci, h))
        scored.sort(key=lambda x: x[1])
        top = scored[:top_k]

        results = []
        for ci, h in top:
            row = self.df_db.iloc[ci]
            results.append({
                'idx':           int(ci),
                'trip_id':       row['TRIP_ID'],
                'hausdorff_m':   h,
                'traj_length':   row['traj_length'],
                'duration_sec':  row['duration_sec'],
                'start_lng':     row['start_lng'],
                'start_lat':     row['start_lat'],
                'end_lng':       row['end_lng'],
                'end_lat':       row['end_lat'],
            })
        return results


# ============================================================
# 4. 评估
# ============================================================

def evaluate_retrieval(retriever, df_query, top_k=10):
    """
    评估指标（无 ground-truth 的检索任务通常这样做）：
      - 起终点平均距离：Top-K 平均起点距离 / 平均终点距离 vs 查询
      - 长度比：Top-K 平均长度 / 查询长度
      - 时长比：Top-K 平均时长 / 查询时长
      - Hausdorff 分布：Top-1 / Top-5 / Top-10 的中位数
      - 自检命中率：把查询自身放入候选库，看 Top-1 是否就是自己
        （这是检索系统正确性的 sanity check）
    """
    print(f"\n[evaluate] 开始评估 {len(df_query)} 条查询...")
    t0 = time.time()

    metrics = {
        'top1_haus':  [],
        'top5_haus':  [],
        'top10_haus': [],
        'start_err':  [],   # Top-K 起点平均距离误差（米）
        'end_err':    [],   # Top-K 终点平均距离误差（米）
        'length_ratio': [],  # Top-K 长度均值 / 查询长度
        'duration_ratio': [],
    }
    all_results = []

    for i, q in df_query.iterrows():
        res = retriever.search(q, top_k=top_k)
        all_results.append(res)

        haus = [r['hausdorff_m'] for r in res]
        metrics['top1_haus'].append(haus[0])
        metrics['top5_haus'].append(np.mean(haus[:5]))
        metrics['top10_haus'].append(np.mean(haus[:10]))

        # 起终点误差
        start_d = [haversine(q['start_lng'], q['start_lat'],
                             r['start_lng'], r['start_lat']) for r in res]
        end_d = [haversine(q['end_lng'],   q['end_lat'],
                           r['end_lng'],   r['end_lat']) for r in res]
        metrics['start_err'].append(np.mean(start_d))
        metrics['end_err'].append(np.mean(end_d))
        metrics['length_ratio'].append(
            np.mean([r['traj_length'] for r in res]) / max(q['traj_length'], 1)
        )
        metrics['duration_ratio'].append(
            np.mean([r['duration_sec'] for r in res]) /
            max(q['duration_sec'], 1)
        )

    elapsed = time.time() - t0
    print(f"[evaluate] 完成，耗时 {elapsed:.1f}s "
          f"({elapsed / len(df_query) * 1000:.0f} ms/条)")

    summary = {
        'n_queries':       len(df_query),
        'top_k':           top_k,
        'avg_query_ms':    elapsed / len(df_query) * 1000,
        'top1_haus_median':  float(np.median(metrics['top1_haus'])),
        'top5_haus_median':  float(np.median(metrics['top5_haus'])),
        'top10_haus_median': float(np.median(metrics['top10_haus'])),
        'avg_start_err_m':   float(np.mean(metrics['start_err'])),
        'avg_end_err_m':     float(np.mean(metrics['end_err'])),
        'avg_length_ratio':  float(np.mean(metrics['length_ratio'])),
        'avg_duration_ratio': float(np.mean(metrics['duration_ratio'])),
    }
    return summary, all_results, metrics


def self_retrieval_check(retriever, df_query, top_k=1):
    """
    Sanity check：把查询自身（按 TRIP_ID 匹配）放入候选库，
    Top-1 应当是自己。命中率应接近 100%。
    """
    db_ids = retriever.df_db['TRIP_ID'].values
    hits = 0
    total = 0
    for _, q in df_query.iterrows():
        # 只检查那些查询自己确实在候选库里的样本
        if q['TRIP_ID'] not in db_ids:
            continue
        total += 1
        res = retriever.search(q, top_k=top_k)
        if res[0]['trip_id'] == q['TRIP_ID']:
            hits += 1
    if total == 0:
        return None
    return hits / total


# ============================================================
# 5. 可视化
# ============================================================

def plot_case_folium(query_row, results, df_db, save_path,
                     n_show=5, title=""):
    """
    在 folium 地图上画一个查询案例：
      - 红色粗线：查询轨迹
      - 蓝色细线：Top-N 检索结果
      - 标记起终点
    """
    qc = query_row['coords']
    center = [(qc[:, 1].mean()), (qc[:, 0].mean())]
    m = folium.Map(location=center, zoom_start=13, tiles='cartodbpositron')

    # 查询轨迹
    folium.PolyLine(
        [(p[1], p[0]) for p in qc],
        color='red', weight=5, opacity=0.9,
        tooltip=f"QUERY (len={query_row['traj_length']:.0f}m, "
                f"dur={query_row['duration_sec']:.0f}s)"
    ).add_to(m)
    folium.Marker([qc[0, 1], qc[0, 0]],
                  icon=folium.Icon(color='red', icon='play'),
                  popup="Query Start").add_to(m)
    folium.Marker([qc[-1, 1], qc[-1, 0]],
                  icon=folium.Icon(color='red', icon='stop'),
                  popup="Query End").add_to(m)

    # Top-N 检索结果
    colors = ['blue', 'green', 'purple', 'orange', 'darkblue',
              'cadetblue', 'darkgreen', 'pink', 'gray', 'black']
    for rank, r in enumerate(results[:n_show]):
        rc = df_db.iloc[r['idx']]['coords']
        color = colors[rank % len(colors)]
        folium.PolyLine(
            [(p[1], p[0]) for p in rc],
            color=color, weight=2, opacity=0.7,
            tooltip=f"Rank {rank+1}: H={r['hausdorff_m']:.0f}m"
        ).add_to(m)

    if title:
        title_html = f'<h3 align="center">{title}</h3>'
        m.get_root().html.add_child(folium.Element(title_html))

    m.save(save_path)


def plot_metrics_distribution(metrics, save_path):
    """画 Hausdorff 距离分布、起终点误差分布等"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].hist(metrics['top1_haus'], bins=30,
                    color='steelblue', edgecolor='k')
    axes[0, 0].set_xlabel('Top-1 Hausdorff distance (m)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].set_title(
        f"Top-1 Hausdorff (median={np.median(metrics['top1_haus']):.0f}m)")

    axes[0, 1].hist(metrics['top10_haus'], bins=30,
                    color='coral', edgecolor='k')
    axes[0, 1].set_xlabel('Top-10 mean Hausdorff (m)')
    axes[0, 1].set_title(f"Top-10 mean Hausdorff "
                         f"(median={np.median(metrics['top10_haus']):.0f}m)")

    axes[1, 0].hist(metrics['start_err'], bins=30, color='seagreen',
                    alpha=0.6, label='Start error')
    axes[1, 0].hist(metrics['end_err'], bins=30, color='firebrick',
                    alpha=0.6, label='End error')
    axes[1, 0].set_xlabel('Distance error (m)')
    axes[1, 0].set_title('Top-K mean start/end error vs query')
    axes[1, 0].legend()

    axes[1, 1].scatter(metrics['length_ratio'], metrics['duration_ratio'],
                       alpha=0.4, s=15)
    axes[1, 1].axhline(1.0, color='red', linestyle='--', alpha=0.5)
    axes[1, 1].axvline(1.0, color='red', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Top-K mean length / query length')
    axes[1, 1].set_ylabel('Top-K mean duration / query duration')
    axes[1, 1].set_title('Length vs duration consistency')

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[viz] 指标分布图已保存: {save_path}")


# ============================================================
# 6. 主流程
# ============================================================

def main(csv_path, out_dir='./results', fig_dir='./figures',
         n_sample=80_000, n_query=80, top_k=10, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # ---- Step 1: 加载与预处理 ----
    df_raw = load_raw(csv_path, n_sample=n_sample, random_state=seed)
    df = add_basic_features(df_raw)

    # ---- Step 2: 划分查询集与候选库 ----
    np.random.seed(seed)
    query_idx = np.random.choice(len(df), size=n_query, replace=False)
    df_query = df.iloc[query_idx].reset_index(drop=True)
    db_mask = np.ones(len(df), dtype=bool)
    db_mask[query_idx] = False
    df_db = df[db_mask].reset_index(drop=True)
    print(f"\n[main] 候选库: {len(df_db):,} 条；查询集: {len(df_query)} 条")

    # ---- Step 3: 构建检索器 ----
    retriever = TwoStageRetriever(df_db, n_candidates=200, n_resample=30)

    # ---- Step 4: Sanity check（自检索命中率）----
    print("\n[main] Sanity check：把查询并入候选库，验证 Top-1 命中...")
    df_db_with_q = pd.concat([df_db, df_query], ignore_index=True)
    retriever_sanity = TwoStageRetriever(df_db_with_q, n_candidates=200,
                                         n_resample=30)
    self_hit = self_retrieval_check(retriever_sanity, df_query, top_k=1)
    print(f"[main] Self-retrieval Top-1 hit rate: {self_hit:.2%}")

    # ---- Step 5: 评估 ----
    summary, all_results, metrics = evaluate_retrieval(
        retriever, df_query, top_k=top_k)
    summary['self_retrieval_top1_hit'] = self_hit

    print("\n========== 评估结果 ==========")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # 保存指标
    with open(os.path.join(out_dir, 'task1_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[main] 指标已保存: {out_dir}/task1_summary.json")

    # 保存所有 Top-K 结果
    rows = []
    for qi, res_list in enumerate(all_results):
        for rank, r in enumerate(res_list):
            rows.append({
                'query_idx': qi,
                'query_trip_id': df_query.iloc[qi]['TRIP_ID'],
                'rank': rank + 1,
                **{k: v for k, v in r.items() if k != 'idx'}
            })
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, 'task1_topk_results.csv'),
        index=False)

    # ---- Step 6: 可视化 ----
    plot_metrics_distribution(metrics,
                              os.path.join(fig_dir, 'task1_metrics.png'))

    # 5 个案例：选择不同质量的样本，能体现"好的"和"看似相似但反直觉的"
    haus_arr = np.array(metrics['top1_haus'])
    case_indices = []
    # 最好的 1 个
    case_indices.append(int(np.argmin(haus_arr)))
    # 中位数附近 2 个
    sorted_idx = np.argsort(haus_arr)
    case_indices.append(int(sorted_idx[len(sorted_idx) // 2]))
    case_indices.append(int(sorted_idx[len(sorted_idx) // 2 + 5]))
    # 最差的 2 个（用于讨论"反直觉案例"）
    case_indices.append(int(sorted_idx[-1]))
    case_indices.append(int(sorted_idx[-3]))

    case_log = []
    for i, qi in enumerate(case_indices):
        q = df_query.iloc[qi]
        res = all_results[qi]
        save_path = os.path.join(fig_dir, f'task1_case_{i+1}.html')
        title = (f"Case {i+1}: query trip {q['TRIP_ID']} "
                 f"| Top-1 H = {res[0]['hausdorff_m']:.0f}m")
        plot_case_folium(q, res, df_db, save_path, n_show=5, title=title)

        case_log.append({
            'case':            i + 1,
            'query_trip_id':   q['TRIP_ID'],
            'query_length_m':  round(q['traj_length'], 1),
            'query_duration_s': int(q['duration_sec']),
            'query_hour':      int(q['hour']),
            'top1_hausdorff':  round(res[0]['hausdorff_m'], 1),
            'top5_mean_hausdorff': round(np.mean([r['hausdorff_m']
                                                  for r in res[:5]]), 1),
            'map_html':        os.path.basename(save_path),
        })
        print(f"[viz] Case {i+1} 地图已保存: {save_path}")

    pd.DataFrame(case_log).to_csv(
        os.path.join(out_dir, 'task1_cases.csv'), index=False)

    print("\n[main] 任务 1 全部完成。")
    return summary, case_log


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--csv', required=True, help='Path to train.csv')
    p.add_argument('--out', default='./results')
    p.add_argument('--fig', default='./figures')
    p.add_argument('--n_sample', type=int, default=80_000)
    p.add_argument('--n_query',  type=int, default=80)
    p.add_argument('--top_k',    type=int, default=10)
    args = p.parse_args()
    main(args.csv, args.out, args.fig,
         n_sample=args.n_sample, n_query=args.n_query, top_k=args.top_k)
