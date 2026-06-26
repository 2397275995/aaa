"""从已有 feature_cache.joblib 提取 latest_day_cache.joblib，避免预测时加载全表。"""
from lgbm_features import load_latest_day_for_predict

if __name__ == '__main__':
    rows, cols, dt = load_latest_day_for_predict(force_rebuild=False)
    print(f'完成: 最新日 {dt.date()}, {len(rows)} 只股票, {len(cols)} 个特征')
