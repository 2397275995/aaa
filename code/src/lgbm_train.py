"""LightGBM 集成训练与推理。"""

from __future__ import annotations

import json
import os
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from lgbm_config import (
    ENSEMBLE_MANIFEST_PATH,
    ENSEMBLE_MEMBERS,
    LGBM_EARLY_STOPPING_ROUNDS,
    LGBM_NUM_BOOST_ROUND,
    LGBM_OUTPUT_DIR,
    LGBM_PARAMS,
)
from lgbm_features import get_member_features, slice_by_date


def _prepare_xy(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    x = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    y = df['label'].values.astype(np.float32)
    return x, y


def _save_booster(booster: lgb.Booster, model_path: str) -> None:
    """通过 Python 文件 IO 保存模型，避免 LightGBM 在中文路径下写入失败。"""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, 'w', encoding='utf-8') as f:
        f.write(booster.model_to_string())


def _load_booster(model_path: str) -> lgb.Booster:
    with open(model_path, 'r', encoding='utf-8') as f:
        model_str = f.read()
    return lgb.Booster(model_str=model_str)


def train_single_lgbm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    feature_cols: list[str],
    seed: int,
    params: dict[str, Any] | None = None,
) -> lgb.Booster:
    lgb_params = dict(LGBM_PARAMS)
    if params:
        lgb_params.update(params)
    lgb_params['seed'] = seed

    x_train, y_train = _prepare_xy(train_df, feature_cols)
    train_set = lgb.Dataset(x_train, label=y_train, feature_name=feature_cols)

    valid_sets = [train_set]
    valid_names = ['train']
    callbacks = [lgb.log_evaluation(period=0)]

    if val_df is not None and len(val_df) > 0:
        x_val, y_val = _prepare_xy(val_df, feature_cols)
        val_set = lgb.Dataset(x_val, label=y_val, feature_name=feature_cols, reference=train_set)
        valid_sets.append(val_set)
        valid_names.append('valid')
        callbacks.append(lgb.early_stopping(LGBM_EARLY_STOPPING_ROUNDS, verbose=False))

    booster = lgb.train(
        lgb_params,
        train_set,
        num_boost_round=LGBM_NUM_BOOST_ROUND,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )
    return booster


def train_ensemble(
    df: pd.DataFrame,
    all_feature_cols: list[str],
    train_end_date: pd.Timestamp | None = None,
    val_start_date: pd.Timestamp | None = None,
    members: list[dict] | None = None,
    output_dir: str = LGBM_OUTPUT_DIR,
) -> list[dict]:
    """训练集成成员，返回 manifest 列表。"""
    os.makedirs(output_dir, exist_ok=True)
    members = members or ENSEMBLE_MEMBERS

    full_train = slice_by_date(df, end_date=train_end_date)
    val_df = None
    if val_start_date is not None:
        val_df = full_train[full_train['日期'] >= pd.Timestamp(val_start_date)].copy()
        full_train = full_train[full_train['日期'] < pd.Timestamp(val_start_date)].copy()

    manifest: list[dict] = []
    for member in members:
        name = member['name']
        seed = member['seed']
        subset = member['subset']
        feat_cols = get_member_features(all_feature_cols, subset)
        if not feat_cols:
            raise ValueError(f'成员 {name} 特征子集为空')

        print(f'训练 LightGBM 成员: {name} (seed={seed}, features={len(feat_cols)})')
        booster = train_single_lgbm(full_train, val_df, feat_cols, seed=seed)
        model_path = os.path.join(output_dir, f'lgbm_{name}_seed{seed}.txt')
        _save_booster(booster, model_path)

        entry = {
            'name': name,
            'seed': seed,
            'subset': subset,
            'model_path': model_path,
            'feature_columns': feat_cols,
        }
        manifest.append(entry)
        print(f'  已保存: {model_path}')

    return manifest


def save_manifest(manifest: list[dict], path: str = ENSEMBLE_MANIFEST_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def load_manifest(path: str = ENSEMBLE_MANIFEST_PATH) -> list[dict]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def predict_member(
    booster: lgb.Booster,
    rows: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    x = rows[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values.astype(np.float32)
    return booster.predict(x)


def predict_ensemble(
    rows: pd.DataFrame,
    manifest: list[dict],
) -> dict[str, float]:
    """对单日截面预测，返回 {stock_id: ensemble_score}。"""
    if rows.empty:
        return {}

    stock_ids = rows['股票代码'].astype(str).str.zfill(6).tolist()
    agg = np.zeros(len(rows), dtype=np.float64)

    for entry in manifest:
        booster = _load_booster(entry['model_path'])
        pred = predict_member(booster, rows, entry['feature_columns'])
        agg += pred

    agg /= max(len(manifest), 1)
    return {stock_ids[i]: float(agg[i]) for i in range(len(stock_ids))}


def train_final_ensemble(
    df: pd.DataFrame,
    all_feature_cols: list[str],
    val_days: int = 20,
    output_dir: str = LGBM_OUTPUT_DIR,
) -> list[dict]:
    """在全部训练数据上训练最终集成（留出最后 val_days 做 early stopping）。"""
    dates = sorted(pd.to_datetime(df['日期'].unique()))
    if len(dates) > val_days + 5:
        val_start = dates[-val_days]
        train_end = dates[-1]
    else:
        val_start = None
        train_end = dates[-1]

    manifest = train_ensemble(
        df,
        all_feature_cols,
        train_end_date=train_end,
        val_start_date=val_start,
        output_dir=output_dir,
    )
    save_manifest(manifest)
    return manifest
