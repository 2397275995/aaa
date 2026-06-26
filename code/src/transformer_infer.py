"""Transformer 推理（融合用）。"""

from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
import torch

from config import config as transformer_config
from lgbm_config import PROJECT_ROOT
from model import StockTransformer
from predict import build_inference_sequences, preprocess_predict_data


def get_transformer_scores(
    raw_df: pd.DataFrame,
    model_dir: str | None = None,
) -> dict[str, float] | None:
    """加载 Transformer 模型，返回 {stock_id: score}；模型不存在则返回 None。"""
    if model_dir is None:
        model_dir = os.path.join(PROJECT_ROOT, transformer_config['output_dir'].lstrip('./'))
    model_path = os.path.join(model_dir, 'best_model.pth')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f'Transformer 模型未找到 ({model_path})，跳过融合')
        return None

    stock_ids = sorted(raw_df['股票代码'].astype(str).str.zfill(6).unique())
    stockid2idx = {sid: idx for idx, sid in enumerate(stock_ids)}

    processed, features = preprocess_predict_data(raw_df, stockid2idx)
    processed[features] = processed[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    scaler = joblib.load(scaler_path)
    processed[features] = scaler.transform(processed[features])

    latest_date = pd.to_datetime(raw_df['日期']).max()
    sequences_np, sequence_stock_ids = build_inference_sequences(
        processed,
        features,
        transformer_config['sequence_length'],
        stock_ids,
        latest_date,
    )

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    model = StockTransformer(
        input_dim=len(features),
        config=transformer_config,
        num_stocks=len(stock_ids),
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(sequences_np).unsqueeze(0).to(device)
        scores = model(x).squeeze(0).detach().cpu().numpy()

    return {sequence_stock_ids[i]: float(scores[i]) for i in range(len(sequence_stock_ids))}
