import numpy as np

from machine_sound.evaluate import add_noise, group_metrics, predict_all


def test_group_metrics():
    actual = ['good', 'good', 'good', 'broken', 'broken']
    predicted = ['good', 'good', 'broken', 'broken', 'good']
    results = group_metrics(actual, predicted, ['a', 'a', 'a', 'b', 'b'])
    assert results['clips']['count'] == 5
    assert results['recordings']['count'] == 2
    assert results['clips']['confusion'].sum() == 5
    assert results['recordings']['confusion'].sum() == 2


def test_noise():
    x = np.sin(np.arange(44100) * 2 * np.pi * 500 / 44100).astype(np.float32)
    noisy = add_noise(x, 10, np.random.default_rng(42))
    measured = 20 * np.log10(np.sqrt(np.mean(x ** 2)) / np.sqrt(np.mean((noisy - x) ** 2)))
    assert abs(measured - 10) < 0.1
    seen = []
    class Model:
        def predict_windows(self, windows, lengths):
            seen.append((windows.copy(), lengths))
            return ['good']
    predict_all({'a': Model(), 'b': Model(), 'c': Model()}, noisy, len(noisy))
    assert len(seen) == 3
    assert all(np.array_equal(item[0], seen[0][0]) and item[1] == seen[0][1] for item in seen)


def test_weak_classes_and_pilot_comparison():
    from machine_sound.evaluate import class_recalls, compare_pilot
    cm = [[211, 0, 458], [38, 155, 472], [12, 0, 675]]
    recalls = class_recalls(cm)
    assert min(recalls, key=recalls.get) == 'broken'
    assert compare_pilot('svm', cm) == (1041, 1041)
    assert compare_pilot('spectral', [[669, 0, 0], [0, 663, 2], [0, 0, 687]]) == (2019, 2019)


def test_apple_blas_limit_is_set_before_numpy_import():
    import os
    import subprocess
    import sys
    env = os.environ.copy()
    env.pop('VECLIB_MAXIMUM_THREADS', None)
    code = """import builtins, os
original = builtins.__import__
observed = []
def check(name, *args, **kwargs):
    if name == 'numpy' and not observed:
        observed.append(os.environ.get('VECLIB_MAXIMUM_THREADS'))
    return original(name, *args, **kwargs)
builtins.__import__ = check
import machine_sound.evaluate
print(observed[0])
"""
    result = subprocess.run([sys.executable, '-c', code], env=env, text=True, capture_output=True, check=True)
    assert result.stdout.strip() == '1'
