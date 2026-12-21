import http.server
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[2]

class Handler(http.server.BaseHTTPRequestHandler):
    requests = []
    def do_POST(self):
        self.requests.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{}')
    def log_message(self, *args):
        pass

class StopTest(unittest.TestCase):
    def test_down_scopes_projects_and_unloads_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            log = tmp / 'calls'
            docker = tmp / 'docker'
            docker.write_text('#!/bin/sh\necho "$*" >> "$TEST_LOG"\nif [ "$*" = "compose ls --all --format json" ]; then echo \'[{"Name":"machinesound-feature"}]\'; fi\n')
            docker.chmod(0o755)
            lsof = Path(tmp) / 'lsof'; lsof.write_text('#!/bin/sh\nexit 1\n'); lsof.chmod(0o755)
            server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
            Handler.requests = []
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            try:
                env = {**os.environ, 'PATH': str(tmp) + os.pathsep + os.environ['PATH'], 'TEST_LOG': str(log), 'OLLAMA_URL': f'http://127.0.0.1:{server.server_port}', 'OLLAMA_MODEL': 'test-model'}
                result = subprocess.run(['python3', 'scripts/stop_services.py'], cwd=ROOT, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('compose down', log.read_text())
                self.assertIn('compose -p machinesound-feature down', log.read_text())
                self.assertEqual(Handler.requests, [('/api/generate', {'model': 'test-model', 'keep_alive': 0})])
            finally:
                server.shutdown(); thread.join(); server.server_close()

    def test_absent_feature_is_not_stopped_and_docker_failure_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp); log = tmp / 'calls'; docker = tmp / 'docker'
            docker.write_text('#!/bin/sh\necho "$*" >> "$TEST_LOG"\nif [ "$*" = "compose down" ]; then exit 1; fi\necho "[]"\n')
            docker.chmod(0o755)
            lsof = Path(tmp) / 'lsof'; lsof.write_text('#!/bin/sh\nexit 1\n'); lsof.chmod(0o755)
            server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            try:
                env = {**os.environ, 'PATH': str(tmp) + os.pathsep + os.environ['PATH'], 'TEST_LOG': str(log), 'OLLAMA_URL': f'http://127.0.0.1:{server.server_port}'}
                result = subprocess.run(['python3', 'scripts/stop_services.py'], cwd=ROOT, env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('Docker compose down', result.stderr)
                self.assertNotIn('machinesound-feature down', log.read_text())
                self.assertIn('Модель выгружена', result.stdout)
            finally:
                server.shutdown(); thread.join(); server.server_close()

    def test_stops_listening_ollama_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp); log = tmp / 'calls'; flag = tmp / 'running'; flag.touch()
            for name, body in {
                'docker': '#!/bin/sh\nif [ "$*" = "compose ls --all --format json" ]; then echo "[]"; fi\n',
                'lsof': '#!/bin/sh\n[ -f "$TEST_FLAG" ] && echo 12345\nexit 0\n',
                'ps': '#!/bin/sh\necho "ollama serve"\n',
                'kill': '#!/bin/sh\necho "$*" >> "$TEST_LOG"\nrm -f "$TEST_FLAG"\n',
            }.items():
                f = tmp / name; f.write_text(body); f.chmod(0o755)
            server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            try:
                env = {**os.environ, 'PATH': str(tmp) + os.pathsep + os.environ['PATH'], 'TEST_LOG': str(log), 'TEST_FLAG': str(flag), 'OLLAMA_URL': f'http://127.0.0.1:{server.server_port}'}
                result = subprocess.run(['python3', 'scripts/stop_services.py'], cwd=ROOT, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(log.read_text().strip(), '12345')
            finally:
                server.shutdown(); thread.join(); server.server_close()

    def test_remote_url_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / 'docker'
            docker.write_text('#!/bin/sh\nif [ "$*" = "compose ls --all --format json" ]; then echo "[]"; fi\n')
            docker.chmod(0o755)
            lsof = Path(tmp) / 'lsof'; lsof.write_text('#!/bin/sh\nexit 1\n'); lsof.chmod(0o755)
            env = {**os.environ, 'PATH': tmp + os.pathsep + os.environ['PATH'], 'OLLAMA_URL': 'http://example.com:11434'}
            result = subprocess.run(['python3', 'scripts/stop_services.py'], cwd=ROOT, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('локаль', result.stderr.lower())

    def test_unavailable_ollama_is_already_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            docker = Path(tmp) / 'docker'
            docker.write_text('#!/bin/sh\nif [ "$*" = "compose ls --all --format json" ]; then echo "[]"; fi\n')
            docker.chmod(0o755)
            lsof = Path(tmp) / 'lsof'; lsof.write_text('#!/bin/sh\nexit 1\n'); lsof.chmod(0o755)
            server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
            port = server.server_port; server.server_close()
            env = {**os.environ, 'PATH': tmp + os.pathsep + os.environ['PATH'], 'OLLAMA_URL': f'http://127.0.0.1:{port}'}
            result = subprocess.run(['python3', 'scripts/stop_services.py'], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('недоступна', result.stdout.lower())

if __name__ == '__main__': unittest.main()
