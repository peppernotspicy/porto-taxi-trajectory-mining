"""
data_utils.py - Porto Taxi Trajectory 数据集共享预处理模块

被 4 个任务（轨迹检索、异常检测、终点预测、时长预估）共同使用。
核心功能：
  - 加载 CSV 并抽样
  - 解析 POLYLINE 字段（JSON 字符串 -> numpy 数组）
  - 计算基础几何/时间特征（起点、终点、距离、时长、平均速度等）
  - 数据清洗（去除空轨迹、异常轨迹）

数据集字段说明（来自原始 train.csv）：
  TRIP_ID, CALL_TYPE, ORIGIN_CALL, ORIGIN_STAND, TAXI_ID,
  TIMESTAMP (Unix 时间戳，行程出发时刻),
  DAY_TYPE,
  MISSING_DATA (布尔，True 表示轨迹有缺失，应过滤掉),
  POLYLINE (字符串，形如 "[[lng1,lat1],[lng2,lat2],...]"，每 15 秒一个点)
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime
from math import radians, sin, cos, asin, sqrt

# Porto 城市大致地理边界（用于过滤明显异常的 GPS 点）
PORTO_LNG_MIN, PORTO_LNG_MAX = -8.75, -8.45
PORTO_LAT_MIN, PORTO_LAT_MAX = 41.05, 41.25

# POLYLINE 采样间隔（秒），数据集说明里固定为 15s
SAMPLE_INTERVAL = 15


# ---------- 1. 数据加载 ----------

def load_raw(csv_path, n_sample=100_000, random_state=42):
    """
    加载原始 train.csv 并抽样。
    全量 ~170 万条，1.7GB。抽 10 万条已经足够支撑 4 个任务的实验。

    Args:
        csv_path: train.csv 的路径
        n_sample: 抽样条数；传 None 表示全量
        random_state: 随机种子

    Returns:
        pd.DataFrame
    """
    print(f"[load_raw] 读取 {csv_path} ...")
    # 只读取需要的列，节省内存
    use_cols = ['TRIP_ID', 'CALL_TYPE', 'ORIGIN_CALL', 'ORIGIN_STAND',
                'TAXI_ID', 'TIMESTAMP', 'DAY_TYPE', 'MISSING_DATA', 'POLYLINE']
    df = pd.read_csv(csv_path, usecols=use_cols)
    print(f"[load_raw] 原始行数: {len(df):,}")

    # 过滤标记为缺失的轨迹
    df = df[df['MISSING_DATA'] == False].copy()
    print(f"[load_raw] 去除 MISSING_DATA 后: {len(df):,}")

    if n_sample is not None and n_sample < len(df):
        df = df.sample(n=n_sample, random_state=random_state).reset_index(drop=True)
        print(f"[load_raw] 抽样后: {len(df):,}")

    return df


# ---------- 2. POLYLINE 解析 ----------

def parse_polyline(poly_str):
    """
    把 POLYLINE 字符串解析成 numpy 数组 (n, 2)，每行是 [lng, lat]。
    空轨迹返回 None。
    """
    if not isinstance(poly_str, str) or len(poly_str) < 4:
        return None
    try:
        points = json.loads(poly_str)
    except (json.JSONDecodeError, TypeError):
        return None
    if len(points) == 0:
        return None
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    return arr


# ---------- 3. 距离计算 ----------

def haversine(lng1, lat1, lng2, lat2):
    """
    Haversine 公式，输入经纬度（度），输出地表距离（米）。
    支持标量也支持 numpy 向量化。
    """
    R = 6_371_000.0  # 地球半径，米
    lng1, lat1, lng2, lat2 = map(np.radians, [lng1, lat1, lng2, lat2])
    dlng = lng2 - lng1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlng / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def trajectory_length(coords):
    """
    轨迹总长度（米）= 相邻点 Haversine 距离之和。
    coords: (n, 2) numpy array，[lng, lat]
    """
    if coords is None or len(coords) < 2:
        return 0.0
    lngs = coords[:, 0]
    lats = coords[:, 1]
    seg = haversine(lngs[:-1], lats[:-1], lngs[1:], lats[1:])
    return float(np.sum(seg))


def straight_distance(coords):
    """起点到终点的直线距离（米）"""
    if coords is None or len(coords) < 2:
        return 0.0
    return float(haversine(coords[0, 0], coords[0, 1],
                           coords[-1, 0], coords[-1, 1]))


# ---------- 4. 基础特征工程 ----------

def add_basic_features(df):
    """
    在 df 上添加以下列（4 个任务都会用到）：
      - coords:        np.ndarray (n,2)，POLYLINE 解析结果
      - n_points:      轨迹点数
      - duration_sec:  行程时长（秒）= (n_points - 1) * 15
      - start_lng/lat: 起点
      - end_lng/lat:   终点
      - traj_length:   轨迹总长度（米）
      - straight_dist: 起点到终点直线距离（米）
      - avg_speed:     平均速度（米/秒）
      - hour:          出发小时 (0-23)
      - weekday:       出发星期几 (0=周一)
      - is_weekend:    是否周末
      - month:         月份

    会丢弃以下样本：
      - 解析失败的
      - 点数 < 5 的（太短，没分析意义）
      - 时长 > 2 小时的（极端异常）
      - 起终点不在 Porto 范围内的
    """
    print("[add_basic_features] 解析 POLYLINE ...")
    df = df.copy()
    df['coords'] = df['POLYLINE'].map(parse_polyline)

    # 过滤无效
    n0 = len(df)
    df = df[df['coords'].notna()].copy()
    df['n_points'] = df['coords'].map(len)
    df = df[df['n_points'] >= 5].copy()
    print(f"[add_basic_features] 过滤空/过短轨迹: {n0:,} -> {len(df):,}")

    # 时长
    df['duration_sec'] = (df['n_points'] - 1) * SAMPLE_INTERVAL

    # 起点/终点
    df['start_lng'] = df['coords'].map(lambda c: c[0, 0])
    df['start_lat'] = df['coords'].map(lambda c: c[0, 1])
    df['end_lng']   = df['coords'].map(lambda c: c[-1, 0])
    df['end_lat']   = df['coords'].map(lambda c: c[-1, 1])

    # 过滤明显在 Porto 范围外的
    in_porto = (
        df['start_lng'].between(PORTO_LNG_MIN, PORTO_LNG_MAX) &
        df['start_lat'].between(PORTO_LAT_MIN, PORTO_LAT_MAX) &
        df['end_lng'].between(PORTO_LNG_MIN, PORTO_LNG_MAX) &
        df['end_lat'].between(PORTO_LAT_MIN, PORTO_LAT_MAX)
    )
    n1 = len(df)
    df = df[in_porto].copy()
    print(f"[add_basic_features] 过滤超出 Porto 范围: {n1:,} -> {len(df):,}")

    # 长度 / 直线距离 / 速度
    df['traj_length']   = df['coords'].map(trajectory_length)
    df['straight_dist'] = df['coords'].map(straight_distance)
    df['avg_speed']     = df['traj_length'] / df['duration_sec'].clip(lower=1)

    # 过滤时长异常（>2h）
    n2 = len(df)
    df = df[df['duration_sec'] <= 7200].copy()
    print(f"[add_basic_features] 过滤超长行程: {n2:,} -> {len(df):,}")

    # 时间特征
    ts = pd.to_datetime(df['TIMESTAMP'], unit='s')
    df['hour']       = ts.dt.hour
    df['weekday']    = ts.dt.weekday
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)
    df['month']      = ts.dt.month

    return df.reset_index(drop=True)


# ---------- 5. 自检入口 ----------

if __name__ == '__main__':
    # 简单自检：用一行假数据走一遍流程
    fake = pd.DataFrame({
        'TRIP_ID': ['T1'],
        'CALL_TYPE': ['A'],
        'ORIGIN_CALL': [None],
        'ORIGIN_STAND': [None],
        'TAXI_ID': [20000001],
        'TIMESTAMP': [1372636858],
        'DAY_TYPE': ['A'],
        'MISSING_DATA': [False],
        'POLYLINE': ['[[-8.618643,41.141412],[-8.618499,41.141376],'
                     '[-8.620326,41.14251],[-8.622153,41.143815],'
                     '[-8.623953,41.144373],[-8.62668,41.144778],'
                     '[-8.627373,41.144697]]'],
    })
    out = add_basic_features(fake)
    print("\n自检结果：")
    print(out[['n_points', 'duration_sec', 'traj_length',
               'straight_dist', 'avg_speed', 'hour', 'weekday']].T)
