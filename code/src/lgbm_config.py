"""LightGBM 集成方案配置。"""

import multiprocessing as mp
import os

# 项目根目录（code/src 的上两级）
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Windows 多进程 + TA-Lib 极易占满内存；可通过环境变量 BDC_MAX_WORKERS 覆盖
def get_max_workers() -> int:
    env = os.environ.get('BDC_MAX_WORKERS')
    if env is not None:
        return max(1, int(env))
    cpu = mp.cpu_count() or 4
    if os.name == 'nt':
        return min(2, cpu)
    return min(4, cpu)


MAX_WORKERS = get_max_workers()

# 输出目录
LGBM_OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'model', 'lgbm_ensemble')

# Transformer 模型目录（融合用）
TRANSFORMER_OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'model', '60_158+39')

# 数据路径
DATA_PATH = os.path.join(PROJECT_ROOT, 'data')
TRAIN_CSV = os.path.join(DATA_PATH, 'train.csv')

# 预测输出
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
RESULT_CSV = os.path.join(OUTPUT_DIR, 'result.csv')

# 特征缓存
FEATURE_CACHE_PATH = os.path.join(LGBM_OUTPUT_DIR, 'feature_cache.joblib')
# 仅最新一个交易日（~300 行），预测时优先加载，避免整表进内存
LATEST_DAY_CACHE_PATH = os.path.join(LGBM_OUTPUT_DIR, 'latest_day_cache.joblib')

# 组合参数缓存（walk-forward 选出）
PORTFOLIO_PARAMS_PATH = os.path.join(LGBM_OUTPUT_DIR, 'portfolio_params.json')
ENSEMBLE_MANIFEST_PATH = os.path.join(LGBM_OUTPUT_DIR, 'ensemble_manifest.json')

# Walk-forward 验证
WALK_FORWARD_VAL_DAYS = 20
WALK_FORWARD_RETRAIN_EVERY = 5

# 融合权重：LightGBM ensemble vs Transformer
FUSION_LGBM_WEIGHT = 0.7
FUSION_TRANSFORMER_WEIGHT = 0.3
# 预测阶段默认关闭 Transformer（会再跑 300 股×10 进程特征工程 + 加载 PyTorch，易死机）
USE_TRANSFORMER_IN_PREDICT = os.environ.get('BDC_USE_TRANSFORMER', '0') == '1'
TRAIN_TRANSFORMER = True

# LightGBM 基础超参
LGBM_PARAMS = {
    'objective': 'regression',
    'metric': 'rmse',
    'learning_rate': 0.05,
    'num_leaves': 63,
    'max_depth': 8,
    'min_child_samples': 50,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'lambda_l1': 0.1,
    'lambda_l2': 0.1,
    'verbose': -1,
}

LGBM_NUM_BOOST_ROUND = 800
LGBM_EARLY_STOPPING_ROUNDS = 80

# 集成成员：不同 seed + 特征子集
ENSEMBLE_MEMBERS = [
    {'name': 'full', 'seed': 42, 'subset': 'full'},
    {'name': 'momentum', 'seed': 123, 'subset': 'momentum'},
    {'name': 'volatility', 'seed': 456, 'subset': 'volatility'},
    {'name': 'volume', 'seed': 789, 'subset': 'volume'},
    {'name': 'alpha158', 'seed': 2024, 'subset': 'alpha158'},
]

# 特征子集定义（按列名前缀/精确名匹配）
FEATURE_SUBSETS = {
    'full': None,
    'momentum': [
        'ROC', 'return_', 'MA', 'sma_', 'ema_', 'rsi', 'RSI', 'macd',
        '涨跌幅', 'KSFT', 'OPEN0', 'HIGH0', 'LOW0',
    ],
    'volatility': [
        'STD', 'volatility_', 'atr_', 'BETA', 'boll_', 'RSQR', 'RESI',
        'MAX', 'MIN', 'QTL', 'RANK', 'RSV', 'IMAX', 'IMIN', 'IMXD',
    ],
    'volume': [
        'VMA', 'VSTD', 'WVMA', 'VSUMP', 'VSUMN', 'VSUMD', 'volume_',
        'obv', '成交量', '成交额', '换手率', 'CNTP', 'CNTN', 'CNTD',
        'SUMP', 'SUMN', 'SUMD',
    ],
    'alpha158': [
        'KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2',
        'OPEN0', 'HIGH0', 'LOW0', 'VWAP0', 'ROC', 'MA', 'STD', 'BETA', 'RSQR',
        'RESI', 'MAX', 'MIN', 'QTL', 'RANK', 'RSV', 'IMAX', 'IMIN', 'IMXD',
        'CORR', 'CORD', 'CNTP', 'CNTN', 'CNTD', 'SUMP', 'SUMN', 'SUMD',
        'VMA', 'VSTD', 'WVMA', 'VSUMP', 'VSUMN', 'VSUMD',
    ],
}

# 截面 rank 源列（对这些列做 rank；None 表示对全部数值特征 rank）
RANK_SOURCE_PATTERNS = [
    '涨跌幅', 'return_', 'ROC', 'STD', 'BETA', 'volume_ratio', '换手率',
    'rsi', 'macd', 'volatility_', 'VMA', 'RSQR', 'RANK', 'CNTP', 'CNTD',
]

# 组合构建搜索网格（walk-forward）
PORTFOLIO_PARAM_GRID = {
    'temperature': [0.5, 1.0, 2.0],
    'max_stocks': [3, 4, 5],
    'min_stocks': [2, 3],
    'target_exposure': [0.6, 0.8, 1.0],
    'score_threshold_percentile': [50, 70, 85],
}

# 默认组合参数（walk-forward 失败时使用）
DEFAULT_PORTFOLIO_PARAMS = {
    'temperature': 1.0,
    'max_stocks': 4,
    'min_stocks': 2,
    'target_exposure': 0.8,
    'score_threshold_percentile': 70,
}
