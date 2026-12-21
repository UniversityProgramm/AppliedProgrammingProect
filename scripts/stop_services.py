#!/usr/bin/env python3
"""Stop project Compose services and release its model from local Ollama."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import shlex
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
errors = []

def docker(*args):
    try:
        return subprocess.run(['docker', 'compose', *args], cwd=ROOT, text=True, capture_output=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        errors.append(f'Docker compose {" ".join(args)}: {detail.strip()}')
        return None

def setting(name, default):
    if name in os.environ:
        return os.environ[name]
    path = ROOT / '.env'
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition('=')
            if sep and key.strip() == name:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'": value = value[1:-1]
                if '$' in value or '#' in value:
                    raise ValueError(f'неподдерживаемое значение {name} в .env')
                return value
    return default

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def unload():
    try:
        url = urllib.parse.urlsplit(setting('OLLAMA_URL', 'http://127.0.0.1:11434'))
        if url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost', '::1', 'host.docker.internal') or url.username or url.password or url.path not in ('', '/') or url.query or url.fragment:
            raise ValueError('разрешён только локальный адрес Ollama')
        host = '[::1]' if url.hostname == '::1' else '127.0.0.1'
        port = url.port or 11434
        endpoint = f'http://{host}:{port}/api/generate'
        body = json.dumps({'model': setting('OLLAMA_MODEL', 'machinesound-qwen:v1'), 'keep_alive': 0}).encode()
        req = urllib.request.Request(endpoint, data=body, headers={'Content-Type': 'application/json'})
        with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect()).open(req, timeout=5) as response:
            if response.status != 200: raise ValueError(f'Ollama HTTP {response.status}')
        print('Модель выгружена из локальной Ollama.')
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            print('Локальная Ollama недоступна; выгрузка не требуется.')
        else:
            errors.append(f'Ollama: {exc}')
    except (ValueError, OSError) as exc:
        errors.append(f'Ollama: {exc}')

def stop_local_server():
    try:
        url = urllib.parse.urlsplit(setting('OLLAMA_URL', 'http://127.0.0.1:11434'))
        if url.scheme != 'http' or url.hostname not in ('127.0.0.1', 'localhost', '::1', 'host.docker.internal'):
            return
        port = url.port or 11434
        def listeners():
            result = subprocess.run(['lsof', '-nP', f'-iTCP:{port}', '-sTCP:LISTEN', '-t'], capture_output=True, text=True, timeout=5)
            if result.returncode not in (0, 1): raise RuntimeError('не удалось проверить порт Ollama')
            return [int(line) for line in result.stdout.splitlines()]
        for pid in listeners():
            command = subprocess.run(['ps', '-p', str(pid), '-o', 'command='], capture_output=True, text=True, timeout=5, check=True).stdout.strip()
            parts = shlex.split(command)
            if not parts or Path(parts[0]).name != 'ollama' or 'serve' not in parts[1:]:
                raise RuntimeError(f'на порту {port} работает не ollama serve; процесс не остановлен')
            subprocess.run(['kill', str(pid)], check=True, timeout=5)
        for _ in range(50):
            if not listeners():
                print('Локальный сервер Ollama остановлен.')
                return
            time.sleep(0.1)
        raise RuntimeError('сервер Ollama не завершился')
    except (ValueError, OSError, subprocess.SubprocessError, RuntimeError) as exc:
        errors.append(f'Остановка Ollama: {exc}')

if docker('down') is not None: print('Основной Compose остановлен.')
projects = docker('ls', '--all', '--format', 'json')
if projects is not None:
    try:
        if any(project.get('Name') == 'machinesound-feature' for project in json.loads(projects)):
            if docker('-p', 'machinesound-feature', 'down') is not None: print('Compose machinesound-feature остановлен.')
    except (ValueError, TypeError, AttributeError) as exc: errors.append(f'Не удалось проверить проекты Compose: {exc}')
unload()
stop_local_server()
for error in errors: print(error, file=sys.stderr)
sys.exit(bool(errors))
