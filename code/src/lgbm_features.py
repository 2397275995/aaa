"""LightGBM 特征工程：158+39 + 截面 rank + 相对市场。"""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from lgbm_config import (
    FEATURE_CACHE_PATH,
    FEATURE_SUBSETS,
    LATEST_DAY_CACHE_PATH,
    MAX_WORKERS,
    RANK_SOURCE_PATTERNS,
    TRAIN_CSV,
)
from utils import engineer_features_158plus39

META_COLS = ['股票代码', '日期', 'instrument', 'label']
PRICE_COLS = ['开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌额', '换手率', '涨跌幅']


def _match_subset_columns(all_cols: list[str], subset_name: str) -> list[str]:
    if subset_name == 'full' or FEATURE_SUBSETS.get(subset_name) is None:
        return list(all_cols)

    patterns = FEATURE_SUBSETS[subset_name]
    selected = []
    for col in all_cols:
        for pat in patterns:
            if col == pat or col.startswith(pat) or pat in col:
                selected.append(col)
                break
    # 始终保留 rank / 相对市场特征
    for col in all_cols:
        if col.endswith('_xrank') or col.endswith('_vs_mkt'):
            if col not in selected:
                selected.append(col)
    return sorted(set(selected))


def _should_rank_column(col: str) -> bool:
    if col in META_COLS or col in PRICE_COLS:
        return False
    if col.endswith('_xrank') or col.endswith('_vs_mkt'):
        return False
    return any(pat in col for pat in RANK_SOURCE_PATTERNS)


def _build_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['open_t1'] = out.groupby('股票代码')['开盘'].shift(-1)
    out['open_t5'] = out.groupby('股票代码')['开盘'].shift(-5)
    out = out[out['open_t1'] > 1e-4]
    out['label'] = (out['open_t5'] - out['open_t1']) / (out['open_t1'] + 1e-12)
    out = out.dropna(subset=['label'])
    out.drop(columns=['open_t1', 'open_t5'], inplace=True, errors='ignore')
    return out


def _add_market_relative(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if 'return_1' in out.columns:
        mkt = out.groupby('日期')['return_1'].transform('mean')
        out['return_1_vs_mkt'] = out['return_1'] - mkt
    if 'return_5' in out.columns:
        mkt5 = out.groupby('日期')['return_5'].transform('mean')
        out['return_5_vs_mkt'] = out['return_5'] - mkt5
    if '涨跌幅' in out.columns:
        mkt_pct = out.groupby('日期')['涨跌幅'].transform('mean')
        out['涨跌幅_vs_mkt'] = out['涨跌幅'] - mkt_pct
    return out


def _add_cross_sectional_ranks(df: pd.DataFrame, rank_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out['日期'] = pd.to_datetime(out['日期'])
    for col in rank_cols:
        rank_name = f'{col}_xrank'
        out[rank_name] = out.groupby('日期')[col].rank(pct=True, method='average')
    return out


def _engineer_single_stock(group: pd.DataFrame) -> pd.DataFrame:
    return engineer_features_158plus39(group)


def build_tabular_features(
    data_path: str = TRAIN_CSV,
    cache_path: str = FEATURE_CACHE_PATH,
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """构建 tabular 数据集，返回 (df, feature_columns)。"""
    if not force_rebuild and cache_path and os.path.exists(cache_path):
        print(f'加载特征缓存: {cache_path}')
        cached = joblib.load(cache_path)
        return cached['df'], cached['feature_columns']

    print(f'从 {data_path} 构建 LightGBM 特征...')
    raw = pd.read_csv(data_path, dtype={'股票代码': str})
    raw['股票代码'] = raw['股票代码'].astype(str).str.zfill(6)
    raw['日期'] = pd.to_datetime(raw['日期'])
    raw = raw.sort_values(['股票代码', '日期']).reset_index(drop=True)

    stock_ids = sorted(raw['股票代码'].unique())
    stockid2idx = {sid: idx for idx, sid in enumerate(stock_ids)}
    groups = [g for _, g in raw.groupby('股票代码', sort=False)]

    num_proc = MAX_WORKERS
    print(f'特征工程并行进程数: {num_proc}')
    with mp.Pool(processes=num_proc) as pool:
        processed_list = list(
            tqdm(pool.imap(_engineer_single_stock, groups), total=len(groups), desc='特征工程')
        )

    processed = pd.concat(processed_list, ignore_index=True)
    processed['instrument'] = processed['股票代码'].map(stockid2idx)
    processed = processed.dropna(subset=['instrument'])
    processed['instrument'] = processed['instrument'].astype(np.int64)
    processed['日期'] = pd.to_datetime(processed['日期'])

    processed = _build_label(processed)
    processed = _add_market_relative(processed)

    base_feature_cols = [
        c for c in processed.columns
        if c not in META_COLS and c not in {'open_t1', 'open_t5'}
    ]
    rank_source = [c for c in base_feature_cols if _should_rank_column(c)]
    processed = _add_cross_sectional_ranks(processed, rank_source)

    feature_columns = [
        c for c in processed.columns
        if c not in META_COLS and c not in {'open_t1', 'open_t5'}
    ]

    processed.replace([np.inf, -np.inf], np.nan, inplace=True)
    processed[feature_columns] = processed[feature_columns].fillna(0.0)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        joblib.dump({'df': processed, 'feature_columns': feature_columns}, cache_path)
        print(f'特征缓存已保存: {cache_path}')
        _save_latest_day_cache(processed, feature_columns)

    print(f'样本数: {len(processed)}, 特征数: {len(feature_columns)}, 交易日: {processed["日期"].nunique()}')
    return processed, feature_columns


def _save_latest_day_cache(processed: pd.DataFrame, feature_columns: list[str]) -> None:
    """仅保存最新交易日截面，供轻量预测使用。"""
    latest = pd.to_datetime(processed['日期']).max()
    day_rows = processed[pd.to_datetime(processed['日期']) == latest].copy()
    os.makedirs(os.path.dirname(LATEST_DAY_CACHE_PATH), exist_ok=True)
    joblib.dump(
        {
            'day_rows': day_rows,
            'feature_columns': feature_columns,
            'latest_date': str(latest.date()),
        },
        LATEST_DAY_CACHE_PATH,
    )
    print(f'最新日缓存已保存: {LATEST_DAY_CACHE_PATH} ({len(day_rows)} 行)')


def load_latest_day_for_predict(
    data_path: str = TRAIN_CSV,
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, list[str], pd.Timestamp]:
    """
    轻量预测入口：优先只加载最新一个交易日（~300 行），避免 15 万行全表进内存。
    """
    if not force_rebuild and os.path.exists(LATEST_DAY_CACHE_PATH):
        print(f'加载最新日缓存: {LATEST_DAY_CACHE_PATH}')
        cached = joblib.load(LATEST_DAY_CACHE_PATH)
        latest = pd.Timestamp(cached['latest_date'])
        return cached['day_rows'], cached['feature_columns'], latest

    if not force_rebuild and os.path.exists(FEATURE_CACHE_PATH):
        print(f'从全量缓存提取最新日（仅加载一次，随后会写入轻量缓存）...')
        cached = joblib.load(FEATURE_CACHE_PATH)
        df = cached['df']
        feature_columns = cached['feature_columns']
        latest = pd.to_datetime(df['日期']).max()
        day_rows = df[pd.to_datetime(df['日期']) == latest].copy()
        del df, cached
        os.makedirs(os.path.dirname(LATEST_DAY_CACHE_PATH), exist_ok=True)
        joblib.dump(
            {'day_rows': day_rows, 'feature_columns': feature_columns, 'latest_date': str(latest.date())},
            LATEST_DAY_CACHE_PATH,
        )
        print(f'已写入最新日缓存: {LATEST_DAY_CACHE_PATH}')
        return day_rows, feature_columns, latest

    print('未找到缓存，将构建全量特征（首次训练后不应再走到这里）...')
    df, feature_columns = build_tabular_features(data_path=data_path, force_rebuild=True)
    latest = pd.to_datetime(df['日期']).max()
    return rows_at_date(df, latest), feature_columns, latest


def get_member_features(all_features: list[str], subset_name: str) -> list[str]:
    return _match_subset_columns(all_features, subset_name)


def slice_by_date(
    df: pd.DataFrame,
    end_date: pd.Timestamp | None = None,
    start_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    out = df.copy()
    out['日期'] = pd.to_datetime(out['日期'])
    if start_date is not None:
        out = out[out['日期'] >= pd.Timestamp(start_date)]
    if end_date is not None:
        out = out[out['日期'] <= pd.Timestamp(end_date)]
    return out


def get_decision_dates(df: pd.DataFrame, exclude_last_n: int = 5) -> list[pd.Timestamp]:
    """可用于 walk-forward 的决策日（标签需要未来 5 日）。"""
    dates = sorted(pd.to_datetime(df['日期'].unique()))
    if len(dates) <= exclude_last_n:
        return dates
    return dates[:-exclude_last_n]


def rows_at_date(df: pd.DataFrame, decision_date: pd.Timestamp) -> pd.DataFrame:
    return df[pd.to_datetime(df['日期']) == pd.Timestamp(decision_date)].copy()
