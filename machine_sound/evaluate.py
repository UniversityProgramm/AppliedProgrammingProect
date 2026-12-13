"""Evaluate frozen models on paired length and noise experiments."""
from __future__ import annotations

import os

# Set before imports that may load NumPy, including joblib.
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'

import argparse
import csv
import hashlib
import json
import platform
import re
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import scipy
import sklearn
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_info, threadpool_limits

from machine_sound import dsp
from machine_sound.cnn import load_model as load_cnn
from machine_sound.data import validate_rows
from machine_sound.svm import LABELS, load_model

METHODS = ('svm', 'spectral', 'cnn', 'linear_mfcc')
SCENARIOS = ('clean_3s', 'length_1s', 'length_2s', 'noise_20db', 'noise_10db', 'noise_0db')


def add_noise(x: np.ndarray, snr: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.standard_normal(x.shape)
    rms_x = np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2))
    rms_noise = np.sqrt(np.mean(noise ** 2))
    return (x + noise * (rms_x / (rms_noise * 10 ** (snr / 20)))).astype(np.float32)


def _metrics(y, p):
    cm = confusion_matrix(y, p, labels=LABELS)
    return {'count': len(y), 'accuracy': float(accuracy_score(y, p)),
            'macro_f1': float(f1_score(y, p, labels=LABELS, average='macro', zero_division=0)),
            'broken_recall': float(cm[1, 1] / cm[1].sum()) if cm[1].sum() else 0.0,
            'confusion': cm}


def group_metrics(truth, predicted, groups):
    if not (len(truth) == len(predicted) == len(groups)) or not len(truth):
        raise ValueError('inconsistent or empty observations')
    by_source = defaultdict(list)
    for y, p, group in zip(truth, predicted, groups):
        by_source[group].append((y, p))
    source_y, source_p = [], []
    for values in by_source.values():
        labels = {v[0] for v in values}
        if len(labels) != 1:
            raise ValueError('inconsistent source labels')
        source_y.append(values[0][0])
        votes = [v[1] for v in values]
        source_p.append(max(LABELS, key=votes.count))
    return {'clips': _metrics(truth, predicted), 'recordings': _metrics(source_y, source_p)}


def class_recalls(matrix):
    matrix = np.asarray(matrix)
    return {name: float(matrix[i, i] / matrix[i].sum()) if matrix[i].sum() else 0.0
            for i, name in enumerate(LABELS)}


def compare_pilot(method, matrix):
    expected = {'svm': 1041, 'spectral': 2019}.get(method)
    return (int(np.trace(matrix)), expected)


def predict_all(models, signal, length):
    padded = dsp.windows(np.asarray(signal))[0][None, :]
    return {name: model.predict_windows(padded, [length])[0] for name, model in models.items()}


class LinearMFCC:
    def __init__(self, model):
        self.model = model

    def predict_windows(self, windows, lengths=None):
        return self.model.predict(np.stack([dsp.mfcc_vector(w) for w in windows])).tolist()


def _train_control(rows, base):
    x, y = [], []
    for row in rows:
        if row['split'] != 'train':
            continue
        payload = (base / row['path']).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row['sha256']:
            raise ValueError('train SHA-256 mismatch')
        for window in dsp.windows(dsp.decode(payload)):
            x.append(dsp.mfcc_vector(window)); y.append(row['label'])
    if set(y) != set(LABELS):
        raise ValueError('missing train classes')
    return LinearMFCC(make_pipeline(StandardScaler(), SVC(C=1, kernel='linear')).fit(np.stack(x), y))


def _write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _plot(metrics, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    baseline = {r['method']: r for r in metrics if r['scenario'] == 'clean_3s' and r['level'] == 'clips'}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for ax, name in zip(axes, METHODS):
        matrix = np.asarray(json.loads(baseline[name]['confusion']))
        im = ax.imshow(matrix, cmap='Blues')
        ax.set(title=name, xlabel='Предсказание', ylabel='Истинный класс', xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS)
        for i in range(3):
            for j in range(3): ax.text(j, i, str(matrix[i, j]), ha='center', va='center')
    fig.colorbar(im, ax=axes); fig.savefig(out / 'confusion.png', dpi=140); plt.close(fig)
    for filename, scenarios, labels in [('length.png', ['length_1s', 'length_2s', 'clean_3s'], ['1', '2', '3']),
                                       ('noise.png', ['clean_3s', 'noise_20db', 'noise_10db', 'noise_0db'], ['Без доп. шума', '20', '10', '0'])]:
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        for method in METHODS:
            selected = {(r['scenario']): r for r in metrics if r['method'] == method and r['level'] == 'clips'}
            ax.plot(labels, [selected[s]['macro_f1'] for s in scenarios], marker='o', label=method)
        ax.set(xlabel='Длительность, с' if filename.startswith('length') else 'Добавленный шум, SNR дБ', ylabel='Macro-F1', ylim=(0, 1.02))
        ax.legend(); ax.grid(alpha=0.25); fig.savefig(out / filename, dpi=140); plt.close(fig)


def evaluate(manifest: Path, artifacts: Path, out: Path) -> None:
    manifest, artifacts, out = Path(manifest), Path(artifacts), Path(out)
    raw = manifest.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    with manifest.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    validate_rows(rows)
    models = {'svm': load_model(artifacts / 'svm.joblib', expected_kind='svm'),
              'spectral': load_model(artifacts / 'spectral.joblib', expected_kind='spectral'),
              'cnn': load_cnn(artifacts / 'cnn.pt')}
    if any(model.manifest_sha256 != sha for model in models.values()):
        raise ValueError('model manifest hash mismatch')
    test = [r for r in rows if r['split'] == 'test']
    if len(test) != 2021 or len({r['source_id'] for r in test}) != 27:
        raise ValueError('unexpected test split size')
    models['linear_mfcc'] = _train_control(rows, manifest.parent)
    rng = np.random.default_rng(42)
    predictions = []
    out.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(test):
        payload = (manifest.parent / row['path']).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row['sha256']:
            raise ValueError('test SHA-256 mismatch')
        clean = dsp.decode(payload)
        if len(clean) != dsp.WINDOW_SAMPLES:
            raise ValueError('expected three-second test clip')
        conditions = {'clean_3s': clean, 'length_1s': clean[:44100], 'length_2s': clean[:88200],
                      'noise_20db': add_noise(clean, 20, rng), 'noise_10db': add_noise(clean, 10, rng),
                      'noise_0db': add_noise(clean, 0, rng)}
        for scenario, signal in conditions.items():
            for method, prediction in predict_all(models, signal, len(signal)).items():
                predictions.append({'clip': row['path'], 'source_id': row['source_id'], 'condition': row['condition'],
                                    'truth': row['label'], 'scenario': scenario, 'method': method, 'prediction': prediction})
        if (index + 1) % 200 == 0:
            print(f'evaluated {index + 1}/{len(test)} clips', flush=True)
    _write_csv(out / 'predictions.csv', predictions, ['clip', 'source_id', 'condition', 'truth', 'scenario', 'method', 'prediction'])
    metrics = []
    for scenario in SCENARIOS:
        for method in METHODS:
            part = [r for r in predictions if r['scenario'] == scenario and r['method'] == method]
            result = group_metrics([r['truth'] for r in part], [r['prediction'] for r in part], [r['source_id'] for r in part])
            for level, values in result.items():
                metrics.append({'scenario': scenario, 'method': method, 'level': level, **values,
                                'confusion': json.dumps(values['confusion'].tolist())})
    _write_csv(out / 'metrics.csv', metrics, ['scenario', 'method', 'level', 'count', 'accuracy', 'macro_f1', 'broken_recall', 'confusion'])
    _plot(metrics, out)
    timings, pool_settings = _benchmark(test, manifest.parent, models)
    _report(out, predictions, metrics, timings, pool_settings)


def _benchmark(test, base, models):
    selected = np.random.default_rng(42).choice(len(test), 100, replace=False)
    payloads = [(base / test[i]['path']).read_bytes() for i in selected]
    timings = {}
    with threadpool_limits(limits=1):
        torch.set_num_threads(1)
        pool_settings = sorted({(info['user_api'], info['num_threads']) for info in threadpool_info()})
        for method in METHODS[:3]:
            model = models[method]
            def measure(payload):
                x, lengths = dsp.windows_with_lengths(dsp.decode(payload))
                votes = model.predict_windows(x, lengths)
                return max(LABELS, key=votes.count)
            for payload in payloads[:10]: measure(payload)
            samples = []
            for payload in payloads:
                start = time.perf_counter(); measure(payload); samples.append((time.perf_counter() - start) * 1000)
            timings[method] = (float(np.median(samples)), float(np.percentile(samples, 95)))
    return timings, pool_settings


def _report(out, predictions, metrics, timings, pool_settings):
    import soundfile
    import matplotlib
    lines = ['# Исследование MachineSound AI', '',
             'Штатный тест уже использован для предварительного эксперимента. Это повторение внутри корпуса, не независимое подтверждение. Каждый класс связан с одним двигателем; перенос на новые двигатели неизвестен.', '',
             f'Среда: Python {platform.python_version()}, {platform.system()} {platform.machine()}, NumPy {np.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}, PyTorch {torch.__version__}, soundfile {soundfile.__version__}, joblib {joblib.__version__}, matplotlib {matplotlib.__version__}.',
             'CPU, seed 42. Train: 357 фрагментов, 3 исходные записи; test: 2021 фрагмент, 27 исходных записей. Порядок классов: good, broken, heavyload. Параметры зафиксированы до текущего запуска; спектральный метод выбран после разведочного анализа того же test: MFCC + StandardScaler + RBF SVC(C=1, gamma=scale), пики + линейная SVC(C=1), контроль MFCC + StandardScaler + линейная SVC(C=1); CNN Adam 0.001, 20 эпох, batch 16.', '',
             'DSP: 44 100 Гц, окна 3 с с нормализацией по пику, STFT Hann 2048 / шаг 1024, 64 HTK Mel без нормировки, 20 MFCC; спектральные пики: 16 блоков по 8192, медианный фильтр ширины 31.', '',
             '## Фрагменты и исходные записи', '',
             '| Метод | Уровень | N | Accuracy | Macro-F1 | Полнота broken | Матрица ошибок (строки — истинные классы) |', '|---|---|---:|---:|---:|---:|---|']
    for r in metrics:
        if r['scenario'] == 'clean_3s':
            lines.append(f"| {r['method']} | {r['level']} | {r['count']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['broken_recall']:.4f} | `{r['confusion']}` |")
    lines += ['', '## Полнота по классам и воспроизведение пилота', '']
    for r in metrics:
        if r['scenario'] == 'clean_3s' and r['level'] == 'clips':
            matrix = json.loads(r['confusion'])
            recalls = class_recalls(matrix)
            weakest = min(recalls, key=recalls.get)
            lines.append(f"- {r['method']}: самый слабый класс {weakest}, полнота {recalls[weakest]:.4f}; " + ', '.join(f'{k}: {v:.4f}' for k, v in recalls.items()) + '.')
            got, expected = compare_pilot(r['method'], matrix)
            if expected is not None:
                lines.append(f'- Пилот {r["method"]}: {expected}/2021; текущий результат: {got}/2021; ' + ('число правильных ответов совпадает.' if got == expected else 'число правильных ответов отличается.'))
    lines += ['', '## Длина и дополнительный шум', '', 'Для шума используется одинаковая реализация для всех методов; исходные записи уже содержат фон. Для длины берётся начало фрагмента, остаток дополняется нулями. SNR рассчитывается до нормализации.', '', '| Сценарий | Метод | Accuracy | Macro-F1 |', '|---|---|---:|---:|']
    for r in metrics:
        if r['level'] == 'clips':
            lines.append(f"| {r['scenario']} | {r['method']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} |")
    lines += ['', '## Ошибки по фону', '', '| Фон | Метод | Ошибок / фрагментов |', '|---|---|---:|']
    for method in METHODS:
        groups = defaultdict(list)
        for r in predictions:
            if r['scenario'] == 'clean_3s' and r['method'] == method:
                condition = re.sub(r'_\d+$', '', r['condition'])
                groups[condition].append(r)
        for group, items in sorted(groups.items()):
            lines.append(f"| {group} | {method} | {sum(r['truth'] != r['prediction'] for r in items)} / {len(items)} |")
    lines += ['', '## Время', '', f'Для замера заданы VECLIB_MAXIMUM_THREADS=1 до загрузки NumPy, ограничение threadpoolctl=1 и PyTorch=1; обнаруженные threadpoolctl пулы: {pool_settings} (Accelerate не отображается). Batch=1, 10 прогревов, те же 100 фрагментов, seed 42. От байтов WAV до метки; без чтения с диска, загрузки моделей, сети и LLM.', '', '| Метод | Медиана, мс | p95, мс |', '|---|---:|---:|']
    for method, (median, p95) in timings.items(): lines.append(f'| {method} | {median:.3f} | {p95:.3f} |')
    lines += ['', 'Матрицы и графики находятся в confusion.png, noise.png и length.png. Исходные прогнозы и пересчитываемые метрики хранятся локально в predictions.csv и metrics.csv. Классификация показывает сходство с образцами корпуса и не определяет причину неисправности.', '']
    (out / 'audio.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    parser.add_argument('--out', type=Path, default=Path('reports'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.manifest, args.artifacts, args.out)


if __name__ == '__main__':
    main()
