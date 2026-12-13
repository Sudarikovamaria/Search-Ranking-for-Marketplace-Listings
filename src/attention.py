"""Обучение нейросети с механизмом внимания для ранжирования объявлений."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from .metrics import Evaluator, boundaries


def device_for(request):
    if request != 'auto':
        return torch.device(request)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# Стандартизирует числа по обучающим строкам и кодирует категорию и пропуски.
def numeric_features(x, category_column, fit):
    category = x[:, category_column]
    known = np.unique(category[fit])
    matrix = np.delete(x, category_column, axis=1)
    fit_values = matrix[fit]
    mean = np.nanmean(fit_values, axis=0)
    std = np.nanstd(fit_values, axis=0)
    missing = np.isnan(matrix[:, np.isnan(fit_values).any(axis=0)])
    np.subtract(matrix, mean, out=matrix)
    np.divide(matrix, np.maximum(std, 1e-4), out=matrix)
    np.clip(matrix, -8, 8, out=matrix)
    np.nan_to_num(matrix, copy=False)
    return np.column_stack((matrix, missing, category[:, None] == known)).astype(np.float32, copy=False)


class CandidateNetwork(nn.Module):
    # Создаёт входную проекцию, блок внимания и выход для одного скора.
    def __init__(self, feature_count, width, heads, dropout):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(feature_count, width), nn.LayerNorm(width), nn.GELU())
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(width * 2, width))
        self.output = nn.Linear(width, 1)

    # Сравнивает кандидатов внутри выдачи и скрывает позиции дополнения.
    def forward(self, features, padding):
        hidden = self.input(features)
        attended, _ = self.attention(hidden, hidden, hidden, key_padding_mask=padding, need_weights=False)
        hidden = hidden + attended
        hidden = hidden + self.mlp(self.norm(hidden))
        return self.output(hidden).squeeze(-1).masked_fill(padding, -1e4)


class CandidateBatches:
    # Запоминает границы выдач для сборки пакетов.
    def __init__(self, x, group, device):
        self.x = x
        self.starts, self.sizes = boundaries(group)
        self.device = device

    # Собирает пакет полных выдач и маску дополнения.
    def get(self, searches):
        steps = np.arange(self.sizes[searches].max())
        padding = steps >= self.sizes[searches, None]
        indices = self.starts[searches, None] + np.where(padding, 0, steps)
        features = torch.from_numpy(self.x[indices]).to(self.device)
        return features, torch.from_numpy(padding).to(self.device), indices, padding

    # Возвращает предсказания в исходном порядке строк.
    @torch.no_grad()
    def predict(self, model, batch_size):
        model.eval()
        predictions = np.empty(len(self.x), dtype=np.float32)
        for start in range(0, len(self.starts), batch_size):
            searches = np.arange(start, min(start + batch_size, len(self.starts)))
            features, mask, indices, padding = self.get(searches)
            predictions[indices[~padding]] = model(features, mask).float().cpu().numpy()[~padding]
        return predictions


# Обучает сеть на целых выдачах с весами target / IDCG.
def fit_network(x, group, gains, device, settings):
    seed = settings['seed']
    batch_size = settings['batch_size']
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    batches = CandidateBatches(x, group, device)
    model = CandidateNetwork(x.shape[1], settings['width'], settings['heads'], settings['dropout']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
    # Сохраняю последовательность случайных операций исходного обучения.
    searches = np.arange(len(batches.starts))
    searches = np.sort(random.choice(searches, len(searches), replace=False))
    for _ in range(settings['epochs']):
        model.train()
        order = random.permutation(searches)
        for start in range(0, len(order), batch_size):
            features, padding, indices, _ = batches.get(order[start:start + batch_size])
            weights = torch.from_numpy(gains[indices]).to(device)
            log_probability = torch.log_softmax(model(features, padding), dim=1)
            loss = -(weights.masked_fill(padding, 0) * log_probability).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


# Выполняет обучение и прогноз.
def run_worker(path):
    settings = json.loads((path / 'settings.json').read_text())
    device = device_for(settings['device'])
    torch.set_num_threads(settings['threads'])
    with np.load(path / 'split.npz', allow_pickle=False) as data:
        fit, group, target = (data[key] for key in ('fit', 'group', 'target'))
        masks = {key: data[key] for key in data.files if key not in ('fit', 'group', 'target')}
    x = np.load(path / 'features.npy', mmap_mode='r', allow_pickle=False)
    matrix = numeric_features(x, settings['category_column'], fit)
    training = Evaluator(group[fit], target[fit])
    gains = training.utility().astype(np.float32)
    x_fit = matrix[fit]
    batches = {key: CandidateBatches(matrix[mask], group[mask], device) for key, mask in masks.items()}
    del matrix
    model = fit_network(x_fit, group[fit], gains, device, settings)
    output = {key: batch.predict(model, settings['batch_size']) for key, batch in batches.items()}
    np.savez(path / 'scores.npz', **output)


if __name__ == '__main__':
    run_worker(Path(sys.argv[1]))
