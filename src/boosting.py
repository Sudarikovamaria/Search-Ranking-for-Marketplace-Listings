"""Обучение моделей LightGBM и CatBoost для ранжирования объявлений."""
import catboost
import lightgbm as lgb
import numpy as np

from .metrics import Evaluator


# Обучает оба LightGBM на одной цели с разными наборами признаков.
def lightgbm_scores(layers, group, target, fit, masks, config):
    evaluator = Evaluator(group[fit], target[fit])
    utility = evaluator.utility()
    threads = config['threads']
    trees = config['boosting']['trees']
    params = dict(config['lightgbm'], objective='cross_entropy', num_threads=threads, seed=config['seed'],
                  verbosity=-1, force_col_wise=True, deterministic=True, metric='None')
    scores = {}
    for name, tier in (('lgb_context', 'context'), ('lgb_expected', 'lexical')):
        x = layers[tier]
        training = lgb.Dataset(x.loc[fit], label=utility, group=evaluator.sizes, categorical_feature=['category'])
        model = lgb.train(params, training, num_boost_round=trees)
        scores[name] = {key: model.predict(x.loc[mask], num_iteration=trees, num_threads=threads, raw_score=True) for key, mask in masks.items()}
    return scores


# Обучает CatBoost QuerySoftMax на группах поисковых выдач.
def catboost_scores(x, group, target, fit, masks, config):
    trees = config['boosting']['trees']
    threads = config['threads']
    training = x.loc[fit].copy()
    training['category'] = training.category.astype(np.int32)
    params = dict(config['catboost'], iterations=trees, loss_function='QuerySoftMax', random_seed=config['seed'],
                  thread_count=threads, allow_writing_files=False, task_type='CPU', verbose=False)
    pool = catboost.Pool(training, label=target[fit], group_id=group[fit], cat_features=['category'])
    model = catboost.CatBoostRanker(**params).fit(pool)
    scores = {}
    for key, mask in masks.items():
        candidates = x.loc[mask].copy()
        candidates['category'] = candidates.category.astype(np.int32)
        scores[key] = model.predict(candidates, ntree_end=trees, thread_count=threads)
    return scores
