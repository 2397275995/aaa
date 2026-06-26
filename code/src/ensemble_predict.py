"""集成预测：LightGBM ensemble + Transformer 融合 + softmax 组合。"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from lgbm_config import (
    ENSEMBLE_MANIFEST_PATH,
    FUSION_LGBM_WEIGHT,
    FUSION_TRANSFORMER_WEIGHT,
    PORTFOLIO_PARAMS_PATH,
    RESULT_CSV,
    TRAIN_CSV,
    USE_TRANSFORMER_IN_PREDICT,
)
from lgbm_features import load_latest_day_for_predict
from lgbm_train import load_manifest, predict_ensemble
from portfolio import build_portfolio, fuse_score_dicts
from transformer_infer import get_transformer_scores
from walk_forward import load_portfolio_params


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='LightGBM 集成预测（轻量模式）')
    parser.add_argument(
        '--use-transformer',
        action='store_true',
        help='启用 Transformer 融合（内存占用大，笔记本慎用）',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_transformer = args.use_transformer or USE_TRANSFORMER_IN_PREDICT

    os.makedirs(os.path.dirname(RESULT_CSV), exist_ok=True)

    if not os.path.exists(ENSEMBLE_MANIFEST_PATH):
        raise FileNotFoundError(
            f'未找到集成模型 manifest: {ENSEMBLE_MANIFEST_PATH}，请先运行 python code/src/train_all.py'
        )

    # 轻量：只加载最新一个交易日（~300 行），不加载 15 万行全表
    day_rows, _, latest_date = load_latest_day_for_predict(data_path=TRAIN_CSV)

    if day_rows.empty:
        raise ValueError(f'最新交易日 {latest_date.date()} 无可用样本')

    manifest = load_manifest(ENSEMBLE_MANIFEST_PATH)
    lgbm_scores = predict_ensemble(day_rows, manifest)

    fused_scores = lgbm_scores
    if use_transformer:
        print('警告: Transformer 融合会再次对 300 只股票做特征工程，内存占用较高')
        raw_df = pd.read_csv(TRAIN_CSV, dtype={'股票代码': str})
        raw_df['股票代码'] = raw_df['股票代码'].astype(str).str.zfill(6)
        raw_df['日期'] = pd.to_datetime(raw_df['日期'])
        transformer_scores = get_transformer_scores(raw_df)
        del raw_df

        if transformer_scores:
            fused_scores = fuse_score_dicts(
                lgbm_scores,
                transformer_scores,
                weights=[FUSION_LGBM_WEIGHT, FUSION_TRANSFORMER_WEIGHT],
            )
            print(f'融合模式: LightGBM {FUSION_LGBM_WEIGHT:.0%} + Transformer {FUSION_TRANSFORMER_WEIGHT:.0%}')
        else:
            print('Transformer 不可用，仅使用 LightGBM')
    else:
        print('轻量模式: 仅 LightGBM 集成（跳过 Transformer，避免死机）')

    stock_ids = list(fused_scores.keys())
    score_arr = np.array([fused_scores[s] for s in stock_ids])

    portfolio_params = load_portfolio_params(PORTFOLIO_PARAMS_PATH)
    portfolio = build_portfolio(stock_ids, score_arr, **portfolio_params)

    if portfolio.empty:
        raise ValueError('组合构建结果为空，请检查模型与参数')

    portfolio.to_csv(RESULT_CSV, index=False, encoding='utf-8')

    print(f'预测日期: {latest_date.date()}')
    print(f'LightGBM 成员数: {len(manifest)}')
    print(f'组合参数: {portfolio_params}')
    print(f'选中 {len(portfolio)} 只股票, 总权重 {portfolio["weight"].sum():.4f}')
    print(f'结果已写入: {RESULT_CSV}')
    print(portfolio.to_string(index=False))


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
