"""
完整训练流程：
1. （可选）训练 Transformer 基准模型
2. 构建 LightGBM 特征（158+39 + 截面 rank）
3. Walk-forward 验证选择组合超参
4. 训练 5 个 LightGBM 集成成员（不同 seed / 特征子集）
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import subprocess
import sys

from lgbm_config import (
    ENSEMBLE_MANIFEST_PATH,
    LGBM_OUTPUT_DIR,
    PORTFOLIO_PARAMS_PATH,
    TRAIN_CSV,
    TRAIN_TRANSFORMER,
    WALK_FORWARD_VAL_DAYS,
)
from lgbm_features import build_tabular_features
from lgbm_train import save_manifest, train_final_ensemble
from walk_forward import run_walk_forward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='LightGBM 集成 + Walk-forward 完整训练')
    parser.add_argument('--skip-transformer', action='store_true', help='跳过 Transformer 训练')
    parser.add_argument('--skip-walk-forward', action='store_true', help='跳过 walk-forward，使用默认组合参数')
    parser.add_argument('--force-rebuild-features', action='store_true', help='强制重建特征缓存')
    parser.add_argument('--val-days', type=int, default=WALK_FORWARD_VAL_DAYS, help='walk-forward 验证天数')
    return parser.parse_args()


def _run_transformer_train() -> None:
    script = os.path.join(os.path.dirname(__file__), 'train.py')
    print('\n========== Step 1: 训练 Transformer 基准模型 ==========')
    result = subprocess.run([sys.executable, script], check=False)
    if result.returncode != 0:
        print('警告: Transformer 训练未成功，预测时将仅使用 LightGBM 集成')


def main() -> None:
    args = parse_args()
    os.makedirs(LGBM_OUTPUT_DIR, exist_ok=True)

    if TRAIN_TRANSFORMER and not args.skip_transformer:
        _run_transformer_train()
    else:
        print('跳过 Transformer 训练')

    print('\n========== Step 2: 构建 LightGBM 特征 ==========')
    df, feature_cols = build_tabular_features(
        data_path=TRAIN_CSV,
        force_rebuild=args.force_rebuild_features,
    )

    if not args.skip_walk_forward:
        print('\n========== Step 3: Walk-forward 验证选组合超参 ==========')
        best_params, wf_score, _ = run_walk_forward(
            df,
            feature_cols,
            n_val_days=args.val_days,
        )
        print(f'Walk-forward 得分: {wf_score:.6f}')
        print(f'最优组合参数: {best_params}')
    else:
        print('\n跳过 walk-forward，使用已有或默认组合参数')

    print('\n========== Step 4: 训练最终 LightGBM 集成 ==========')
    manifest = train_final_ensemble(df, feature_cols, val_days=args.val_days)
    save_manifest(manifest, ENSEMBLE_MANIFEST_PATH)

    print('\n========== 训练完成 ==========')
    print(f'  集成模型: {LGBM_OUTPUT_DIR}/lgbm_*.txt')
    print(f'  Manifest: {ENSEMBLE_MANIFEST_PATH}')
    print(f'  组合参数: {PORTFOLIO_PARAMS_PATH}')
    print('运行预测: python code/src/ensemble_predict.py')


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
