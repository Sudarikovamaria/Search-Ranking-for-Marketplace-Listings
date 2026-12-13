"""Настройки финальной модели и локальной проверки."""

from pathlib import Path


CONFIG = {
    'data_dir': str(Path(__file__).resolve().parent / 'data'),
    'threads': 5,
    'seed': 42,

    'validation': {
        'last_train_day': 3,
        'holdout_day': 4,
        'thin_fraction': 0.35,
    },

    'boosting': {
        'trees': 200,
    },

    'ensemble': {
        'attention_weight': 0.45,
    },

    'attention': {
        'width': 64,
        'heads': 4,
        'dropout': 0.1,
        'epochs': 6,
        'batch_size': 128,
        'learning_rate': 0.0015,
        'weight_decay': 0.015,
    },

    'lightgbm': {
        'learning_rate': 0.035,
        'num_leaves': 23,
        'min_data_in_leaf': 160,
        'lambda_l2': 12.0,
        'feature_fraction': 0.85,
        'bagging_fraction': 0.85,
        'bagging_freq': 1,
        'max_bin': 127,
    },

    'catboost': {
        'learning_rate': 0.06,
        'depth': 5,
        'l2_leaf_reg': 12.0,
        'border_count': 32,
        'random_strength': 0.7,
        'rsm': 0.68,
        'one_hot_max_size': 50,
        'bootstrap_type': 'Bernoulli',
        'subsample': 0.65,
        'sampling_unit': 'Group',
    },
}
