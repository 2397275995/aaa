"""组合构建与官方评分口径。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 1e-6)
    z = (x - np.max(x)) / t
    e = np.exp(z)
    return e / (e.sum() + 1e-12)


def build_portfolio(
    stock_ids: list[str],
    scores: np.ndarray,
    temperature: float = 1.0,
    max_stocks: int = 4,
    min_stocks: int = 2,
    target_exposure: float = 0.8,
    score_threshold_percentile: float = 70.0,
) -> pd.DataFrame:
    """
    根据预测分数构建组合：softmax 加权，2–4 只为主，可留现金。
    """
    if len(stock_ids) == 0:
        return pd.DataFrame(columns=['stock_id', 'weight'])

    scores = np.asarray(scores, dtype=np.float64)
    max_stocks = int(max(1, min(max_stocks, 5)))
    min_stocks = int(max(1, min(min_stocks, max_stocks)))
    target_exposure = float(np.clip(target_exposure, 0.0, 1.0))

    order = np.argsort(scores)[::-1]
    threshold = np.percentile(scores, score_threshold_percentile)

    selected = [i for i in order if scores[i] >= threshold][:max_stocks]
    if len(selected) < min_stocks:
        selected = list(order[:min_stocks])

    if len(selected) == 0:
        return pd.DataFrame(columns=['stock_id', 'weight'])

    sel_scores = scores[selected]
    if np.all(sel_scores <= 0) or np.std(sel_scores) < 1e-9:
        weights = np.ones(len(selected), dtype=np.float64) / len(selected)
    else:
        weights = softmax(sel_scores, temperature=temperature)

    weights = weights / weights.sum() * target_exposure

    return pd.DataFrame({
        'stock_id': [stock_ids[i] for i in selected],
        'weight': weights,
    })


def calculate_official_portfolio_return(
    portfolio: pd.DataFrame,
    price_data: pd.DataFrame,
) -> float:
    """
    官方评分：T+1 开盘买入，T+5 开盘卖出，加权求和。
    price_data 需包含测试期每只股票至少 5 个交易日。
    """
    if portfolio.empty:
        return 0.0

    id_col = 'stock_id' if 'stock_id' in portfolio.columns else '股票代码'
    weight_col = 'weight' if 'weight' in portfolio.columns else '权重'

    test = price_data[price_data['股票代码'].isin(portfolio[id_col])].copy()
    test = test.groupby('股票代码', group_keys=False).tail(5)

    def _single_return(group: pd.DataFrame) -> float:
        start, end = group.iloc[0], group.iloc[-1]
        if start['开盘'] <= 1e-6:
            return 0.0
        return (end['开盘'] - start['开盘']) / start['开盘']

    rets = test.groupby('股票代码').apply(_single_return, include_groups=False).reset_index()
    rets.columns = ['股票代码', '收益率']
    merged = rets.merge(
        portfolio.rename(columns={id_col: '股票代码', weight_col: '权重'}),
        on='股票代码',
    )
    return float((merged['收益率'] * merged['权重']).sum())


def rank_normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    """将分数字典转为 [0, 1] 秩分数，便于多模型融合。"""
    if not scores:
        return {}
    ids = list(scores.keys())
    vals = np.array([scores[i] for i in ids], dtype=np.float64)
    if len(vals) == 1:
        return {ids[0]: 1.0}
    ranks = pd.Series(vals).rank(method='average').values
    normed = (ranks - 1.0) / (len(ranks) - 1.0)
    return {ids[i]: float(normed[i]) for i in range(len(ids))}


def fuse_score_dicts(
    *score_dicts: dict[str, float] | None,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """加权融合多个 {stock_id: score} 字典（先 rank 归一化）。"""
    dicts = [d for d in score_dicts if d]
    if not dicts:
        return {}

    if weights is None:
        weights = [1.0 / len(dicts)] * len(dicts)
    else:
        weights = list(weights[: len(dicts)])
        while len(weights) < len(dicts):
            weights.append(0.0)
        total_w = sum(weights) or 1.0
        weights = [w / total_w for w in weights]

    all_ids: set[str] = set()
    for d in dicts:
        all_ids.update(d.keys())

    normed = [rank_normalize_scores(d) for d in dicts]
    fused: dict[str, float] = {}
    for sid in all_ids:
        fused[sid] = sum(w * nd.get(sid, 0.5) for nd, w in zip(normed, weights))
    return fused
