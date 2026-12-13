"""Локальная валидация и подготовка ответа для Stepik"""
from pathlib import Path

import numpy as np
import pandas as pd

from .data import align_predictions, read_data, write_submission
from .ensemble import ensemble_scores
from .features import available_peer_columns, base_layers, peer_blocks
from .metrics import Evaluator


# Обучает модель на всём train, прогнозирует test и упаковывает ответ.
def submit(config, output_dir, device, batch_size):
    data = Path(config['data_dir'])
    training = read_data(data / 'train.csv.gz', labeled=True)
    test = read_data(data / 'test.csv.gz', labeled=False)
    training_rows = len(training)
    frame = pd.concat([training, test], ignore_index=True)
    del training, test
    fit = np.arange(len(frame)) < training_rows
    layers, group = base_layers(frame)
    parts = []
    for mask, file in ((fit, 'train.csv.gz'), (~fit, 'test.csv.gz')):
        block = peer_blocks(frame.loc[mask], data / file, group[mask], {'full': 1.0})['full']
        parts.append(block)
    peers = pd.concat(parts).reindex(frame.index)
    columns = available_peer_columns(peers, fit)
    layers = {name: pd.concat([layer, peers[columns]], axis=1) for name, layer in layers.items()}
    del peers, parts, block
    target = frame.target.fillna(0).to_numpy(np.int8)
    scores = ensemble_scores(layers, group, target, fit, {'test': ~fit}, config, device, batch_size)['test']
    predictions = align_predictions(frame.loc[~fit], scores, data)
    packed = write_submission(predictions, data, output_dir)
    print(f'Файл для Stepik · {packed}', flush=True)


# Оценивает один обученный ансамбль при двух плотностях опор на контрольном дне.
def validate(config, device, batch_size):
    data = Path(config['data_dir']) / 'train.csv.gz'
    settings = config['validation']
    holdout_day = settings['holdout_day']
    fractions = {'full': 1.0, 'thin': settings['thin_fraction']}
    frame = read_data(data, labeled=True)
    layers, group = base_layers(frame)
    days = frame.day.to_numpy()
    fit = days <= settings['last_train_day']
    holdout = days == holdout_day
    peers = peer_blocks(frame, data, group, fractions)
    columns = available_peer_columns(peers['full'], fit)
    full_peers = peers['full'][columns]
    thin_peers = peers['thin'].loc[holdout, columns]
    for name, layer in layers.items():
        full = pd.concat([layer, full_peers], axis=1)
        thin = pd.concat([layer.loc[holdout], thin_peers], axis=1)
        layers[name] = pd.concat([full, thin], ignore_index=True)
    del peers, full_peers, thin_peers, full, thin, layer
    target = frame.target.to_numpy(np.int8)
    target = np.r_[target, target[holdout]]
    group = np.r_[group, group[holdout] + group.max() + 1]
    padded = np.zeros(holdout.sum(), dtype=bool)
    masks = {'full': np.r_[holdout, padded], 'thin': np.arange(len(target)) >= len(frame)}
    predictions = ensemble_scores(layers, group, target, np.r_[fit, padded], masks, config, device, batch_size)
    scores = {mode: Evaluator(group[mask], target[mask]).score(predictions[mode]) for mode, mask in masks.items()}
    print(f'NDCG@10 · день {holdout_day} · полные опоры {scores["full"]:.8f} · {fractions["thin"]:.0%} опор {scores["thin"]:.8f}', flush=True)
