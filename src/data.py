"""Чтение объявлений и подготовка файлов для Stepik."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


KEY = ['search_id', 'item_id']
USER_HISTORY_FIELDS = ('user_known', 'user_history_present', 'user_views_7d')
HISTORY = [
    *USER_HISTORY_FIELDS, 'user_item_views_7d',
    'user_logcat_views_7d', 'user_item_hours_since_view', 'user_logcat_view_share_7d',
    'user_logcat_hours_since_view', 'user_logcat_median_view_price_7d',
    'price_vs_user_logcat_median_7d',
]
BASE = ['pctr', 'price', 'item_age_days', 'category', 'location_id', *HISTORY]
SUBMISSION_NAME = 'submission_final'


# Читает показы, сортирует кандидатов и оставляет обучающие выдачи с действием.
def read_data(path, labeled):
    float_columns = [column for column in BASE if column not in ('category', 'location_id')]
    columns = KEY + ['day', 'query', 'title'] + BASE + (['target'] if labeled else [])
    types = dict.fromkeys(float_columns, np.float32)
    types.update(dict.fromkeys(KEY + ['query', 'title'], str))
    types.update(day=np.int8, category=np.int32, location_id=np.int32, target=np.int8)
    frame = pd.read_csv(path, usecols=columns, dtype=types)
    searches, items = (frame[key].to_numpy() for key in KEY)
    if not frame.search_id.is_monotonic_increasing or np.any((searches[1:] == searches[:-1]) & (items[1:] < items[:-1])):
        frame.sort_values(KEY, inplace=True, ignore_index=True)
    if labeled:
        active = frame.groupby('search_id', sort=False).target.transform('max').gt(0)
        frame = frame.loc[active].reset_index(drop=True)
    return frame


# Ставит прогнозы в тот же порядок, что и в шаблоне Stepik.
def align_predictions(test_rows, scores, data_dir):
    pairs = test_rows[KEY].assign(score=scores)
    template = pd.read_csv(data_dir / 'sample_submission.csv', usecols=KEY, dtype=dict.fromkeys(KEY, str))
    return template.merge(pairs, on=KEY, how='left', sort=False, validate='one_to_one')


# Записывает CSV и запускает официальный упаковщик.
def write_submission(predictions, data_dir, output_dir):
    with TemporaryDirectory(prefix='.submission-', dir=output_dir) as name:
        directory = Path(name)
        csv_path = directory / f'{SUBMISSION_NAME}.csv'
        packed_path = directory / f'{SUBMISSION_NAME}-top10.txt'
        predictions.to_csv(csv_path, index=False)
        command = [sys.executable, str(data_dir / 'pack_submission.py'), str(csv_path),
                   '--candidates', str(data_dir / 'test.csv.gz'), '--output', str(packed_path)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        csv_path.replace(output_dir / csv_path.name)
        return packed_path.replace(output_dir / packed_path.name)
