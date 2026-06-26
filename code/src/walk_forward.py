"""Walk-forward 验证：选组合超参 + 评估集成方案。"""

from __future__ import annotations

import itertools
import json
import os
from typing import Any

import numpy as np
import pandas as pd

from lgbm_config import (
    DEFAULT_PORTFOLIO_PARAMS,
    LGBM_OUTPUT_DIR,
    PORTFOLIO_PARAM_GRID,
    PORTFOLIO_PARAMS_PATH,
    WALK_FORWARD_RETRAIN_EVERY,
    WALK_FORWARD_VAL_DAYS,
)
from lgbm_features import get_decision_dates, rows_at_date, slice_by_date
from lgbm_train import predict_ensemble, train_ensemble
from portfolio import build_portfolio


def _iter_portfolio_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid.keys())
    combos = []
    for values in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, values))
        if params['min_stocks'] > params['max_stocks']:
            continue
        combos.append(params)
    return combos


def _collect_walk_forward_predictions(
    df: pd.DataFrame,
    val_dates: list[pd.Timestamp],
    all_feature_cols: list[str],
    retrain_every: int,
) -> list[dict[str, Any]]:
    """预计算每个验证日的 ensemble 分数与真实 label，供参数网格复用。"""
    snapshots: list[dict[str, Any]] = []
    current_manifest: list[dict] | None = None

    for i, decision_date in enumerate(val_dates):
        if i % retrain_every == 0 or current_manifest is None:
            train_end = decision_date - pd.Timedelta(days=1)
            train_slice = slice_by_date(df, end_date=train_end)
            if len(train_slice) < 1000:
                continue
            current_manifest = train_ensemble(
                train_slice,
                all_feature_cols,
                train_end_date=train_end,
                val_start_date=None,
                output_dir=os.path.join(LGBM_OUTPUT_DIR, '_wf_tmp'),
            )

        day_rows = rows_at_date(df, decision_date)
        if day_rows.empty or current_manifest is None:
            continue

        scores = predict_ensemble(day_rows, current_manifest)
        labels = dict(
            zip(
                day_rows['股票代码'].astype(str).str.zfill(6),
                day_rows['label'].astype(float),
            )
        )
        snapshots.append({
            'date': decision_date,
            'scores': scores,
            'labels': labels,
        })

    return snapshots


def _evaluate_params_on_snapshots(
    snapshots: list[dict[str, Any]],
    portfolio_params: dict[str, Any],
) -> float:
    returns: list[float] = []
    for snap in snapshots:
        scores = snap['scores']
        labels = snap['labels']
        stock_ids = list(scores.keys())
        score_arr = np.array([scores[s] for s in stock_ids])

        portfolio = build_portfolio(stock_ids, score_arr, **portfolio_params)
        if portfolio.empty:
            returns.append(0.0)
            continue

        port_return = sum(
            labels.get(row['stock_id'], 0.0) * row['weight']
            for _, row in portfolio.iterrows()
        )
        returns.append(float(port_return))

    return float(np.mean(returns)) if returns else -999.0


def run_walk_forward(
    df: pd.DataFrame,
    all_feature_cols: list[str],
    n_val_days: int = WALK_FORWARD_VAL_DAYS,
    retrain_every: int = WALK_FORWARD_RETRAIN_EVERY,
    portfolio_grid: dict | None = None,
) -> tuple[dict[str, Any], float, list[dict]]:
    """
    Walk-forward 搜索最优组合参数。
    返回 (best_portfolio_params, best_score, snapshots_count)
    """
    portfolio_grid = portfolio_grid or PORTFOLIO_PARAM_GRID
    decision_dates = get_decision_dates(df, exclude_last_n=5)
    val_dates = decision_dates[-n_val_days:]
    if len(val_dates) < 3:
        print('walk-forward 验证日不足，使用默认组合参数')
        return DEFAULT_PORTFOLIO_PARAMS.copy(), 0.0, []

    print(f'Walk-forward 验证日: {val_dates[0].date()} ~ {val_dates[-1].date()} ({len(val_dates)} 天)')

    snapshots = _collect_walk_forward_predictions(
        df, val_dates, all_feature_cols, retrain_every
    )
    if not snapshots:
        print('walk-forward 无有效快照，使用默认组合参数')
        return DEFAULT_PORTFOLIO_PARAMS.copy(), 0.0, []

    param_candidates = _iter_portfolio_grid(portfolio_grid)
    print(f'预计算快照: {len(snapshots)} 天 | 搜索组合参数: {len(param_candidates)} 组')

    best_score = -np.inf
    best_params = DEFAULT_PORTFOLIO_PARAMS.copy()

    for idx, params in enumerate(param_candidates):
        score = _evaluate_params_on_snapshots(snapshots, params)
        if score > best_score:
            best_score = score
            best_params = params.copy()
            print(f'  [{idx + 1}/{len(param_candidates)}] 新最优 score={score:.6f} params={best_params}')

    os.makedirs(LGBM_OUTPUT_DIR, exist_ok=True)
    with open(PORTFOLIO_PARAMS_PATH, 'w', encoding='utf-8') as f:
        json.dump({'params': best_params, 'walk_forward_score': best_score}, f, indent=2, ensure_ascii=False)

    print(f'Walk-forward 最优组合收益: {best_score:.6f}')
    print(f'最优参数已保存: {PORTFOLIO_PARAMS_PATH}')
    return best_params, best_score, snapshots


def load_portfolio_params(path: str = PORTFOLIO_PARAMS_PATH) -> dict[str, Any]:
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('params', DEFAULT_PORTFOLIO_PARAMS)
    return DEFAULT_PORTFOLIO_PARAMS.copy()
