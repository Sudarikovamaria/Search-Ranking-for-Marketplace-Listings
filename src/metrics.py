"""Группировка выдач и расчёт линейного NDCG@10."""
import numpy as np


DISCOUNT = 1 / np.log2(np.arange(2, 12))


# Находит начала и размеры выдач в последовательности кандидатов.
def boundaries(group):
    starts = np.r_[0, np.flatnonzero(group[:-1] != group[1:]) + 1]
    return starts, np.diff(np.r_[starts, len(group)])


class Evaluator:
    # Готовит скидки по позициям и идеальный DCG для каждой выдачи.
    def __init__(self, group, target):
        self.group = group
        self.target = target
        self.starts, self.sizes = boundaries(group)
        rank = np.arange(len(group)) - np.repeat(self.starts, self.sizes)
        self.top = rank < 10
        self.discounts = DISCOUNT[rank[self.top]]
        self.top_groups = np.repeat(np.arange(len(self.sizes)), np.minimum(self.sizes, 10))
        ideal_order = np.lexsort((-target, group))
        self.ideal = self.dcg(ideal_order)
        self.active = self.ideal > 0

    # Считает линейный DCG@10 для заданного порядка кандидатов.
    def dcg(self, order):
        weights = self.discounts * self.target[order[self.top]]
        return np.bincount(self.top_groups, weights=weights, minlength=len(self.sizes))

    # Возвращает обучающие веса target / IDCG для выдач с действием.
    def utility(self):
        return self.target / np.repeat(self.ideal, self.sizes)

    # Считает NDCG для каждой выдачи с действием. Ничьи сохраняют порядок item_id.
    def per_search(self, scores):
        order = np.lexsort((-np.nan_to_num(scores, nan=-np.inf), self.group))
        return self.dcg(order)[self.active] / self.ideal[self.active]

    def score(self, scores):
        return float(self.per_search(scores).mean())
