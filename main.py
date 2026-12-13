"""Локальная валидация модели ранжирования и подготовка ответа для Stepik."""
import argparse
from copy import deepcopy
from pathlib import Path
from runpy import run_path

from config import CONFIG
from src.pipeline import submit, validate


ROOT = Path(__file__).resolve().parent


def load_config(path):
    if path is None:
        return CONFIG
    config = deepcopy(CONFIG)
    overrides = run_path(str(path))['CONFIG']
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key].update(value)
        else:
            config[key] = value
    return config


# Разбирает аргументы и запускает валидацию или подготовку ответа Stepik.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('validate', 'submit'), help='validate — локальная проверка, submit — обучение и упаковка')
    parser.add_argument('--config', type=Path, help='Путь к Python-файлу со словарём CONFIG')
    parser.add_argument('--data-dir', type=Path, help='Папка с данными, по умолчанию data/ рядом с main.py')
    parser.add_argument('--output-dir', type=Path, default=ROOT, help='Папка для CSV и TXT')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto', help='Устройство для Attention')
    parser.add_argument('--batch-size', type=int, help='Число выдач в пакете Attention')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.data_dir is not None:
        config = dict(config, data_dir=str(args.data_dir))
    data_dir = Path(config['data_dir'])
    required = ['train.csv.gz']
    if args.stage == 'submit':
        required.extend(['test.csv.gz', 'sample_submission.csv', 'pack_submission.py'])
    missing = [name for name in required if not (data_dir / name).is_file()]
    if missing:
        parser.error(f'В папке {data_dir} отсутствуют файлы {", ".join(missing)}. Скачайте данные из инструкции или укажите --data-dir.')
    if args.stage == 'validate':
        validate(config, args.device, args.batch_size)
    else:
        submit(config, args.output_dir, args.device, args.batch_size)


if __name__ == '__main__':
    main()
