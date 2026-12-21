import importlib.util
import http.server
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'start_ollama.py'


class StartOllamaTest(unittest.TestCase):
    def test_warmup_uses_local_model_and_never_pulls_missing_model(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            names = []
            posts = []
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({'models': [{'name': n} for n in self.names]}).encode())
            def do_POST(self):
                self.posts.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"done": true}')
            def log_message(self, *args):
                pass

        spec = importlib.util.spec_from_file_location('start_ollama', PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}'
            with self.assertRaises(RuntimeError):
                module.warm_model(url, 'machinesound-qwen:v1')
            self.assertEqual(Handler.posts, [])
            Handler.names = ['machinesound-qwen:v1']
            module.warm_model(url, 'machinesound-qwen:v1')
            self.assertEqual(Handler.posts[0][0], '/api/generate')
            self.assertEqual(Handler.posts[0][1]['model'], 'machinesound-qwen:v1')
            self.assertEqual(Handler.posts[0][1]['keep_alive'], -1)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()

    def test_prepare_starts_server_and_warms_registered_model(self):
        spec = importlib.util.spec_from_file_location('start_ollama', PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with patch.object(module, 'get_settings', return_value=('http://127.0.0.1:11434', 'machinesound-qwen:v1')), \
             patch.object(module, 'is_ready', side_effect=[False, True]), \
             patch.object(module, 'launch') as launch, \
             patch.object(module, 'warm_model') as warm:
            module.prepare()
        launch.assert_called_once_with('http://127.0.0.1:11434')
        warm.assert_called_once_with('http://127.0.0.1:11434', 'machinesound-qwen:v1')

    def test_rejects_nonlocal_or_unreachable_container_address(self):
        spec = importlib.util.spec_from_file_location('start_ollama', PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for value in ('http://example.com:11434', 'http://127.0.0.1:11434', 'https://host.docker.internal:11434'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                module.local_url(value)
        self.assertEqual(module.local_url('http://host.docker.internal:1234'), 'http://127.0.0.1:1234')
