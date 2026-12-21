#!/usr/bin/env python3
"""Start and warm a locally installed Ollama for offline Compose use."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def local_url(value):
    url = urllib.parse.urlsplit(value)
    if (url.scheme != 'http' or url.hostname != 'host.docker.internal'
            or url.username or url.password or url.path not in ('', '/')
            or url.query or url.fragment):
        raise ValueError('Для автономного запуска задайте OLLAMA_URL=http://host.docker.internal:11434 или другой локальный порт')
    return f'http://127.0.0.1:{url.port or 11434}'


def get_settings():
    result = subprocess.run(['docker', 'compose', 'config', '--format', 'json'], cwd=ROOT,
                            capture_output=True, text=True, check=True, timeout=30)
    env = json.loads(result.stdout)['services']['api']['environment']
    return local_url(env['OLLAMA_URL']), env['OLLAMA_MODEL']


def is_ready(url):
    try:
        with OPENER.open(url + '/api/tags', timeout=2) as response:
            return response.status == 200 and isinstance(json.load(response).get('models'), list)
    except (OSError, ValueError, urllib.error.URLError):
        return False


def launch(url):
    bundled = ROOT / 'data/ollama-runtime/Ollama.app/Contents/Resources/ollama'
    executable = str(bundled) if bundled.is_file() else shutil.which('ollama')
    if not executable:
        raise RuntimeError('Ollama не найдена: установите её локально до автономного запуска')
    env = os.environ.copy()
    model_dir = ROOT / 'data/ollama/models'
    if model_dir.is_dir() and 'OLLAMA_MODELS' not in env:
        env['OLLAMA_MODELS'] = str(model_dir)
    env['OLLAMA_HOST'] = urllib.parse.urlsplit(url).netloc
    env['OLLAMA_KEEP_ALIVE'] = '-1'
    process = subprocess.Popen([executable, 'serve'], env=env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print('Запущена локальная Ollama.', flush=True)
    return process


def warm_model(url, model):
    with OPENER.open(url + '/api/tags', timeout=5) as response:
        names = {item.get('name') for item in json.load(response)['models']}
    if model not in names:
        raise RuntimeError(f'Модель {model} не зарегистрирована в локальной Ollama; подготовьте её заранее')
    payload = json.dumps({'model': model, 'prompt': 'Hello', 'stream': False, 'keep_alive': -1,
                          'think': False, 'options': {'num_predict': 1}}).encode()
    request = urllib.request.Request(url + '/api/generate', data=payload,
                                     headers={'Content-Type': 'application/json'})
    print('Прогрев локальной модели; это может занять несколько минут.', flush=True)
    with OPENER.open(request, timeout=180) as response:
        result = json.load(response)
    if not result.get('done'):
        raise RuntimeError('Ollama не подтвердила завершение прогрева')
    print('Локальная модель готова.', flush=True)


def prepare():
    url, model = get_settings()
    process = None
    try:
        if not is_ready(url):
            process = launch(url)
            deadline = time.monotonic() + 30
            while not is_ready(url):
                if process.poll() is not None:
                    raise RuntimeError('Ollama завершилась при запуске; проверьте порт и установку')
                if time.monotonic() >= deadline:
                    raise RuntimeError('Локальная Ollama не запустилась за 30 секунд; проверьте порт и установку')
                time.sleep(0.25)
        warm_model(url, model)
    except Exception:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise


if __name__ == '__main__':
    try:
        prepare()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'Не удалось подготовить локальную модель: {exc}', file=sys.stderr)
        sys.exit(1)
