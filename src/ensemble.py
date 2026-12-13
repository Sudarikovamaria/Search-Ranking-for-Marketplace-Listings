"""Обучение компонентов и смешивание прогнозов внутри выдачи."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .boosting import catboost_scores, lightgbm_scores
from .metrics import boundaries


ROOT = Path(__file__).resolve().parents[1]


# Приводит скоры одной модели к общему масштабу внутри каждой выдачи.
def normalize_by_search(scores, group):
    starts, sizes = boundaries(group)
    scores = np.asarray(scores, dtype=np.float64)
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    std = np.sqrt(np.add.reduceat(centered ** 2, starts) / sizes)
    return centered / np.repeat(np.maximum(std, 1e-8), sizes)


# Запускает Attention в отдельном процессе PyTorch и считывает его прогнозы.
def attention_scores(x, group, target, fit, masks, config, device, batch_size):
    with TemporaryDirectory(prefix='avito-attention-') as name:
        directory = Path(name)
        settings = dict(config['attention'], device=device, threads=min(config['threads'], 4),
                        category_column=x.columns.get_loc('category'), seed=config['seed'])
        if batch_size is not None:
            settings['batch_size'] = batch_size
        (directory / 'settings.json').write_text(json.dumps(settings))
        np.save(directory / 'features.npy', x.to_numpy(dtype=np.float32), allow_pickle=False)
        np.savez(directory / 'split.npz', fit=fit, group=group, target=target, **masks)
        command = [sys.executable, '-u', '-B', '-m', 'src.attention', str(directory)]
        subprocess.run(command, cwd=ROOT, check=True)
        with np.load(directory / 'scores.npz', allow_pickle=False) as predictions:
            return {key: predictions[key] for key in masks}


# Обучает четыре модели и смешивает их нормированные скоры с заданными весами.
def ensemble_scores(layers, group, target, fit, masks, config, device, batch_size):
    trees = lightgbm_scores(layers, group, target, fit, masks, config)
    trees['cat_context'] = catboost_scores(layers['context'], group, target, fit, masks, config)
    attention = attention_scores(layers['context'], group, target, fit, masks, config, device, batch_size)
    attention_weight = config['ensemble']['attention_weight']
    scores = {}
    for key, mask in masks.items():
        search_group = group[mask]
        tree_z = [normalize_by_search(model_scores[key], search_group) for model_scores in trees.values()]
        tree_mean = np.average(tree_z, axis=0, weights=[1, 1, 1])
        attention_z = normalize_by_search(attention[key], search_group)
        scores[key] = (1 - attention_weight) * tree_mean + attention_weight * attention_z
    return scores
