"""Подготовка признаков объявления, поисковой выдачи и повторных показов."""
from collections import Counter
from functools import lru_cache
import math
import re
import unicodedata

import numpy as np
import pandas as pd

from .data import BASE, HISTORY, KEY


WORD = re.compile(r'[a-zа-я0-9]+')
VOWEL = re.compile(r'[аеиоуыэюя]')
ENDING = re.compile(r'(иями|ями|ами|ого|ему|ому|ыми|ими|ая|яя|ое|ее|ий|ый|ой|ые|ие|ую|юю|ых|их|ам|ям|ах|ях|ов|ев|ей|ом|ем|ия|ие|ий|ью|а|я|ы|и|о|е|у|ю|ь)$')
LOOKALIKE = str.maketrans('авекмнорстух', 'abekmhopctyx')
MODEL = re.compile(r'[a-zа-я]+\d+[a-zа-я0-9]*|\d+[a-zа-я]+[a-zа-я0-9]*|\d+')
CORE_TEXT = ['title_words', 'title_len', 'query_words', 'word_cover', 'stem_cover', 'stem_precision',
             'prefix_cover', 'char_cover', 'char_cos', 'phrase_in_title', 'phrase_at_start',
             'first_match', 'model_cover', 'digit_matches']
TRANS = str.maketrans(dict(zip('абвгдежзийклмнопрстуфхцчшщъыьэюя',
                              ('a', 'b', 'v', 'g', 'd', 'e', 'zh', 'z', 'i', 'i', 'k', 'l', 'm',
                               'n', 'o', 'p', 'r', 's', 't', 'u', 'f', 'h', 'c', 'ch', 'sh',
                               'sch', '', 'y', '', 'e', 'yu', 'ya'))))
NUMBERS = re.compile(r'\d+')
TIMING_HOURS = 6
TIMING_COLUMNS = ('near_gap_hours', 'near_count_6h', 'near_centered_delta', 'near_median_delta_6h', 'near_pctr_ratio')
RAW_DELTA = 'pctr_peer_logit_delta'
CENTERED_DELTA = 'pctr_peer_centered_delta'


# Добавляет ранги и другие сравнения кандидата внутри выдачи.
def group_features(x, group, name, modes):
    series = x[name]
    g = series.groupby(group, sort=False)
    for mode in modes:
        if mode == 'rank':
            value = g.rank(pct=True)
        elif mode == 'mean':
            value = g.transform('mean')
        elif mode == 'delta':
            value = series - g.transform('mean')
        elif mode == 'z':
            value = (series - g.transform('mean')) / (g.transform('std') + 1e-5)
        elif mode == 'max':
            value = series - g.transform('max')
        elif mode == 'ratio':
            value = series / (g.transform('max') + 1e-6)
        else:
            raise ValueError(mode)
        x[f'{name}_{mode}'] = value.astype(np.float32)


# Готовит числовые признаки объявления и агрегаты истории пользователя.
def tabular(frame):
    x = frame[BASE].drop(columns='location_id').astype(np.float32)
    group, _ = pd.factorize(frame.search_id, sort=False)
    g = x.pctr.groupby(group, sort=False)
    x['size'] = g.transform('size').astype(np.float32)
    x['pctr_std'] = g.transform('std')
    x['zero_price'] = x.price.eq(0).astype(np.float32)
    for name in ('price', 'item_age_days', *(n for n in HISTORY if 'views' in n or 'hours' in n or 'median_view_price' in n)):
        x[name] = np.log1p(x[name].clip(lower=0))
    x['repeat_item_share'] = frame.user_item_views_7d / (1 + frame.user_logcat_views_7d)
    x['repeat_item'] = frame.user_item_views_7d.gt(0).astype(np.float32)
    for name, modes in {
        'pctr': ['rank', 'delta', 'z', 'ratio', 'mean', 'max'],
        'price': ['rank', 'delta'],
        'item_age_days': ['rank', 'delta'],
        'price_vs_user_logcat_median_7d': ['rank', 'delta'],
        'user_logcat_view_share_7d': ['rank'],
        'user_logcat_hours_since_view': ['rank'],
    }.items():
        group_features(x, group, name, modes)
    return x, group


# Нормализует текст и возвращает токены для сравнения.
@lru_cache(maxsize=120_000)
def clean(value):
    value = unicodedata.normalize('NFKC', value).casefold().replace('ё', 'е').replace('[скрыто]', ' ')
    result = []
    for word in WORD.findall(value):
        if re.search('[a-z0-9]', word) and re.search('[а-я]', word):
            letters = word.translate(LOOKALIKE)
            if not re.search('[а-я]', letters):
                word = letters
        result.append(word)
    return tuple(result)


# Сокращает русское слово до основы простым правилом по окончаниям.
@lru_cache(maxsize=160_000)
def stem(word):
    if len(word) < 4 or not VOWEL.search(word) or not word.isalpha():
        return word
    candidate = ENDING.sub('', word)
    return candidate if len(candidate) >= 3 else word


# Разбивает строку на символьные триграммы.
def grams(s):
    return {s[i:i+3] for i in range(len(s) - 2)}


# Разбирает запрос на слова, основы, триграммы и номера моделей.
@lru_cache(maxsize=45_000)
def query_parts(query):
    words = clean(query)
    phrase = ' '.join(words)
    return set(words), {stem(word) for word in words}, phrase, grams(phrase), set(MODEL.findall(''.join(words)))


# Считает буквальное и частичное совпадение запроса с заголовком.
def lexical_pair(query, title):
    q, qs, phrase, qg, qm = query_parts(query)
    words = clean(title)
    title = ' '.join(words)
    t = set(words)
    ts = {stem(word) for word in words}
    common = len(qs & ts)
    tg = grams(title)
    shared = len(qg & tg)
    tm = set(MODEL.findall(''.join(words))) if qm else set()
    prefix_match = sum(any(len(w) >= 4 and len(v) >= 4 and (w.startswith(v) or v.startswith(w)) for v in ts) for w in qs - ts)
    first_match = bool(words and stem(words[0]) in qs)
    return (
        len(t), len(title), len(q), len(q & t) / max(1, len(q)), common / max(1, len(qs)),
        common / max(1, len(ts)), (common + prefix_match) / max(1, len(qs)),
        shared / max(1, len(qg)), shared / math.sqrt(max(1, len(qg) * len(tg))),
        float(bool(phrase) and phrase in title), float(bool(phrase) and title.startswith(phrase)),
        first_match, len(qm & tm) / len(qm) if qm else np.nan,
        len({w for w in q if w.isdecimal()} & t),
    )


# Готовит признаки текста для всех пар запрос–объявление.
def lexical(frame, group):
    queries = frame['query'].fillna('').to_numpy()
    titles = frame['title'].fillna('').to_numpy()
    data = np.empty((len(frame), len(CORE_TEXT)), np.float32)
    for row, (query, title) in enumerate(zip(queries, titles)):
        data[row] = lexical_pair(query, title)
    x = pd.DataFrame(data, columns=CORE_TEXT)
    for column in ('stem_cover', 'prefix_cover', 'char_cos'):
        group_features(x, group, column, ['rank'])
    clean.cache_clear()
    query_parts.cache_clear()
    return x


# Готовит компактную форму, транслитерацию и числа для контекстных сравнений.
@lru_cache(maxsize=60_000)
def context_text(value):
    words = clean(value)
    phrase = ' '.join(words)
    compact = ''.join(words)
    numbers = set(NUMBERS.findall(phrase))
    translit = grams(phrase.translate(TRANS))
    return compact, numbers, translit, {stem(word) for word in words}


# Сравнивает слова, заголовки и цены с другими кандидатами в выдаче.
def context_features(frame, x, group):
    starts = np.r_[0, np.flatnonzero(group[:-1] != group[1:]) + 1, len(group)]
    queries = frame['query'].fillna('').to_numpy()
    titles = frame['title'].fillna('').to_numpy()
    prices = x.price.to_numpy()
    pctr = x.pctr.to_numpy()
    stem_cover = x.stem_cover.to_numpy()
    text_cos = x.char_cos.to_numpy()
    columns = ['compact_match', 'number_cover', 'number_conflict', 'translit_cos', 'local_rare_cover',
               'head_title_agreement', 'title_repeat_log', 'price_from_text_neighbors']
    result = np.empty((len(frame), len(columns)), np.float32)
    for first, last in zip(starts[:-1], starts[1:]):
        section = slice(first, last)
        qcompact, qnumbers, qgrams, qwords = context_text(queries[first])
        title_parts = [context_text(title) for title in titles[section]]
        word_counts = Counter(word for _, _, _, words in title_parts for word in words)
        duplicates = Counter(compact for compact, _, _, _ in title_parts)
        size = last - first
        local_idf = {word: math.log1p(size / (1 + word_counts[word])) for word in qwords}
        local_total = sum(local_idf.values()) or 1
        head_size = max(1, (size + 3) // 4)
        head = np.argsort(-pctr[section], kind='stable')[:head_size]
        head_counts = Counter(word for i in head for word in title_parts[i][3])
        head = set(head)
        relevance = stem_cover[section] + text_cos[section]
        anchor = relevance >= np.quantile(relevance, 0.75)
        anchor_prices = prices[section][anchor]
        anchor_prices = anchor_prices[anchor_prices > 0]
        anchor_price = np.median(anchor_prices) if anchor_prices.size else np.nan
        for i, (compact, numbers, title_grams, words) in enumerate(title_parts):
            same = int(i in head)
            result[first + i] = (
                float(bool(qcompact) and qcompact in compact),
                len(qnumbers & numbers) / len(qnumbers) if qnumbers else np.nan,
                float(not (qnumbers & numbers)) if qnumbers and numbers else np.nan,
                len(qgrams & title_grams) / math.sqrt(max(1, len(qgrams) * len(title_grams))),
                sum(local_idf[word] for word in qwords & words) / local_total,
                sum(head_counts[word] - same for word in words) / max(1, (head_size - same) * len(words)),
                math.log1p(duplicates[compact] - 1) if compact else np.nan,
                prices[first + i] - anchor_price,
            )
    extra = pd.DataFrame(result, columns=columns)
    for name in ('local_rare_cover', 'head_title_agreement', 'translit_cos'):
        group_features(extra, group, name, ['rank'])
    context_text.cache_clear()
    clean.cache_clear()
    return extra


# Переводит pCTR в логиты с ограничением крайних вероятностей.
def pctr_logit(values):
    probability = np.clip(np.asarray(values, dtype=np.float32), 1e-5, 1 - 1e-5)
    return np.log(probability) - np.log1p(-probability)


# Вычитает из логита средний логит остальных кандидатов этой выдачи.
def centered_pctr(frame, logits):
    searches = logits.groupby(frame.search_id, sort=False)
    count = searches.transform('count') - logits.notna()
    others = searches.transform('sum') - logits.fillna(0)
    return logits - others.div(count.where(count > 0))


# Детерминированно выбирает опорные выдачи для заданной доли.
def peer_reference_mask(search_ids, fraction):
    if fraction == 1:
        return np.ones(len(search_ids), dtype=bool)
    hashes = pd.util.hash_pandas_object(search_ids, index=False).to_numpy()
    return hashes < int(fraction * 2 ** 64)


# Сравнивает показ со средним по опорам, исключая сам показ.
def leave_one_out_delta(values, references, grouped):
    peers = grouped.transform('count') - references.notna()
    peer_mean = (grouped.transform('sum') - references.fillna(0)).div(peers.where(peers > 0))
    return values - peer_mean


# Считает отклонения pCTR по повторам объявления в пределах дня.
def same_day_peer_features(frame, candidates, group, reference_fraction, diagnostics=None):
    columns = [*KEY, 'day', 'pctr', 'query']
    by_day = candidates.groupby('day', sort=False)
    result = []
    for day, rows in frame.groupby('day', sort=False):
        peers = by_day.get_group(day)[columns].copy()
        peers['logit'] = pctr_logit(peers.pctr)
        peers['centered'] = centered_pctr(peers, peers.logit)
        peers['query_key'] = peers['query'].fillna('').str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
        if reference_fraction < 1:
            keep = peer_reference_mask(peers.search_id, reference_fraction)
            peers['ref_logit'] = peers.logit.where(keep)
            peers['ref_centered'] = peers.centered.where(keep)
        else:
            peers['ref_logit'] = peers.logit
            peers['ref_centered'] = peers.centered
        item = peers.groupby('item_id', sort=False)
        query_item = peers.groupby(['query_key', 'item_id'], sort=False)
        features = pd.DataFrame({
            'pctr_peer_count': item.ref_logit.transform('count') - peers.ref_logit.notna(),
            'pctr_peer_logit_delta': leave_one_out_delta(peers.logit, peers.ref_logit, item.ref_logit),
            'pctr_peer_centered_delta': leave_one_out_delta(peers.centered, peers.ref_centered, item.ref_centered),
            'pctr_same_query_delta': leave_one_out_delta(peers.centered, peers.ref_centered, query_item.ref_centered).where(peers.query_key.ne('')),
        }).astype(np.float32)
        if diagnostics is not None:
            diagnostics[int(day)] = {'rows': len(features), 'coverage': float(features.pctr_peer_count.gt(0).mean()),
                                      **{key: float(features[key].std(ddof=0)) if features[key].notna().any() else 0.0
                                         for key in ('pctr_peer_logit_delta', 'pctr_peer_centered_delta', 'pctr_same_query_delta')}}
        features.index = pd.MultiIndex.from_frame(peers[KEY])
        aligned = features.reindex(pd.MultiIndex.from_frame(rows[KEY]))
        aligned.index = rows.index
        result.append(aligned)
    features = pd.concat(result).reindex(frame.index)
    group_features(features, group, 'pctr_peer_centered_delta', ['rank'])
    return features


# Находит ближайший повтор и опоры в пределах шести часов для объявления.
def nearby_impressions(hours, centered, pctr, scored, keep):
    refs = np.flatnonzero(keep)
    features = np.full((len(hours), len(TIMING_COLUMNS)), np.nan, np.float32)
    features[:, 1] = 0
    left = np.searchsorted(hours[refs], hours - TIMING_HOURS)
    right = np.searchsorted(hours[refs], hours + TIMING_HOURS, side='right')
    for row in np.flatnonzero(scored):
        others = refs[refs != row]
        if not len(others):
            continue
        nearest = others[np.argmin(np.abs(hours[others] - hours[row]))]
        window = refs[left[row]:right[row]]
        window = window[window != row]
        values = centered[window]
        values = values[np.isfinite(values)]
        median = np.median(values) if len(values) else np.nan
        features[row] = (abs(hours[row] - hours[nearest]), len(window), centered[row] - centered[nearest],
                         centered[row] - median, pctr[row] / max(pctr[nearest], 1e-5))
    return features


# Готовит временные признаки по показам одного объявления.
def timing_features(frame, path, fractions):
    columns = [*KEY, 'day', 'pctr', 'item_age_days']
    types = dict.fromkeys(KEY, str) | {'day': np.int8, 'pctr': np.float32, 'item_age_days': np.float64}
    candidates = pd.read_csv(path, usecols=columns, dtype=types)
    candidates['centered'] = centered_pctr(candidates, pd.Series(pctr_logit(candidates.pctr), index=candidates.index))
    by_day = candidates.groupby('day', sort=False)
    result = {name: [] for name in fractions}
    for day, target_rows in frame.groupby('day', sort=False):
        keys = pd.MultiIndex.from_frame(target_rows[KEY])
        rows = by_day.get_group(day).dropna(subset=['item_age_days', 'pctr'])
        eligible = rows.loc[rows.item_id.duplicated(keep=False)].sort_values(['item_id', 'item_age_days', 'search_id'])
        eligible_keys = pd.MultiIndex.from_frame(eligible[KEY])
        scored = eligible_keys.isin(keys)
        hours, centered, pctr = eligible.item_age_days.to_numpy() * 24, eligible.centered.to_numpy(), eligible.pctr.to_numpy()
        items = eligible.item_id.to_numpy()
        starts = np.r_[0, np.flatnonzero(items[1:] != items[:-1]) + 1, len(eligible)]
        for name, fraction in fractions.items():
            keep = peer_reference_mask(eligible.search_id, fraction)
            values = np.full((len(eligible), len(TIMING_COLUMNS)), np.nan, np.float32)
            for start, stop in zip(starts[:-1], starts[1:]):
                subset = slice(start, stop)
                if scored[subset].any() and keep[subset].any():
                    values[subset] = nearby_impressions(hours[subset], centered[subset], pctr[subset], scored[subset], keep[subset])
            block = pd.DataFrame(values, columns=TIMING_COLUMNS, index=eligible_keys).reindex(keys)
            block['near_count_6h'] = block.near_count_6h.fillna(0)
            result[name].append(block.set_axis(target_rows.index))
    return {name: pd.concat(parts).reindex(frame.index) for name, parts in result.items()}


# Добавляет согласованность направления отклонений pCTR.
def with_timing_agreement(timing, peers):
    deltas = pd.concat([timing[['near_centered_delta', 'near_median_delta_6h']], peers[['pctr_peer_centered_delta', 'pctr_same_query_delta']]], axis=1)
    support = deltas.notna().sum(axis=1)
    agreement = (deltas.gt(1e-6).sum(axis=1) - deltas.lt(-1e-6).sum(axis=1)) / support.where(support >= 2)
    return timing.assign(near_direction_agreement=agreement.astype(np.float32))


# Считает величину отклонений и их сводку по выдаче.
def magnitude_features(block, group, days, diagnostics):
    magnitude = pd.DataFrame({'peer_abs_raw': block[RAW_DELTA].abs(), 'peer_abs_centered': block[CENTERED_DELTA].abs()})
    group_features(magnitude, group, 'peer_abs_centered', ['rank'])
    threshold = days.map({day: row[RAW_DELTA] for day, row in diagnostics.items()})
    raw = magnitude.peer_abs_raw
    large = raw.gt(threshold).where(raw.notna()).astype(np.float32)
    context = pd.DataFrame({'peer_search_abs_mean': raw.groupby(group, sort=False).transform('mean'),
                            'peer_search_large_share': large.groupby(group, sort=False).transform('mean')}, index=block.index)
    return magnitude, context


# Собирает все 16 признаков pCTR для каждого режима опор.
def peer_blocks(frame, path, group, fractions):
    columns = [*KEY, 'day', 'pctr', 'query']
    types = dict.fromkeys([*KEY, 'query'], str) | {'day': np.int8, 'pctr': np.float32}
    candidates = pd.read_csv(path, usecols=columns, dtype=types)
    scales = {mode: {} for mode in fractions}
    peers = {mode: same_day_peer_features(frame, candidates, group, fraction, scales[mode])
             for mode, fraction in fractions.items()}
    del candidates
    timing = timing_features(frame, path, fractions)
    output = {}
    for mode, block in peers.items():
        anchor = pd.concat([block, with_timing_agreement(timing[mode], block)], axis=1)
        output[mode] = pd.concat([anchor, *magnitude_features(anchor, group, frame.day, scales[mode])], axis=1)
    return output


# Собирает базовый и контекстный наборы признаков для ансамбля.
def base_layers(frame):
    values, group = tabular(frame)
    lexical_layer = pd.concat([values, lexical(frame, group)], axis=1)
    context_layer = pd.concat([lexical_layer, context_features(frame, lexical_layer, group)], axis=1)
    return {'lexical': lexical_layer, 'context': context_layer}, group


# Выбирает межвыдачные признаки, которые меняются на обучающих строках.
def available_peer_columns(peers, fit):
    varies = peers.loc[fit].nunique(dropna=False).gt(1)
    return peers.columns[varies]
