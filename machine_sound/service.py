"""Internal WAV classification API; model loading and DSP match the CLI."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from python_multipart import MultipartParser
from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.concurrency import run_in_threadpool

from machine_sound import dsp
from machine_sound.cnn import load_model as load_cnn
from machine_sound.svm import LABELS, load_model as load_svm

MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_FILE_BYTES + 64 * 1024


class InvalidUpload(Exception):
    pass


class FileTooLarge(Exception):
    pass


class InvalidWav(Exception):
    pass


def load_bundle(artifacts: Path, manifest: Path):
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    models = {'svm': load_svm(artifacts / 'svm.joblib', expected_kind='svm'),
              'spectral': load_svm(artifacts / 'spectral.joblib', expected_kind='spectral'),
              'cnn': load_cnn(artifacts / 'cnn.pt')}
    if any(model.manifest_sha256 != manifest_sha for model in models.values()):
        raise ValueError('model manifest hash mismatch')
    return models


async def read_upload(request: Request) -> bytes:
    content_type, options = parse_options_header(request.headers.get('content-type', ''))
    boundary = options.get(b'boundary')
    if content_type != b'multipart/form-data' or not boundary:
        raise InvalidUpload
    content_length = request.headers.get('content-length')
    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                raise FileTooLarge
        except ValueError as exc:
            raise InvalidUpload from exc
    data = bytearray()
    state = {'header_field': bytearray(), 'header_value': bytearray(), 'headers': {},
             'count': 0, 'finished': False}

    def part_begin():
        state['headers'] = {}
    def header_field(chunk, start, end):
        state['header_field'].extend(chunk[start:end])
    def header_value(chunk, start, end):
        state['header_value'].extend(chunk[start:end])
    def header_end():
        field = bytes(state['header_field']).lower()
        if field in state['headers']:
            raise InvalidUpload
        state['headers'][field] = bytes(state['header_value'])
        state['header_field'].clear(); state['header_value'].clear()
    def headers_finished():
        disposition, options = parse_options_header(state['headers'].get(b'content-disposition', b''))
        if disposition != b'form-data' or options.get(b'name') != b'file' or b'filename' not in options:
            raise InvalidUpload
        state['count'] += 1
        if state['count'] != 1:
            raise InvalidUpload
    def part_data(chunk, start, end):
        if len(data) + end - start > MAX_FILE_BYTES:
            raise FileTooLarge
        data.extend(chunk[start:end])
    def end():
        state['finished'] = True
    callbacks = {'on_part_begin': part_begin, 'on_header_field': header_field,
                 'on_header_value': header_value, 'on_header_end': header_end,
                 'on_headers_finished': headers_finished, 'on_part_data': part_data, 'on_end': end}
    parser = MultipartParser(boundary, callbacks=callbacks)
    # The parser can log bytes from malformed uploads; silence only this instance.
    parser.logger = logging.Logger("private_multipart")
    parser.logger.addHandler(logging.NullHandler())
    parser.logger.propagate = False
    total = 0
    try:
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_REQUEST_BYTES:
                raise FileTooLarge
            parser.write(chunk)
        parser.finalize()
    except (MultipartParseError, ValueError) as exc:
        raise InvalidUpload from exc
    if not state['finished'] or state['count'] != 1 or not data:
        raise InvalidUpload
    return bytes(data)


def classify(payload: bytes, models: dict) -> dict:
    try:
        signal = dsp.decode(payload)
        duration = len(signal) / dsp.SAMPLE_RATE
        windows, lengths = dsp.windows_with_lengths(signal)
    except ValueError as exc:
        raise InvalidWav from exc
    results = {}
    for name in ('svm', 'spectral', 'cnn'):
        votes = models[name].predict_windows(windows, lengths)
        if not votes or any(vote not in LABELS for vote in votes):
            raise RuntimeError('invalid model prediction')
        results[name] = max(LABELS, key=votes.count)
    agreement = len(set(results.values())) == 1
    return {**results, 'agreement': agreement, 'duration_s': duration,
            'warnings': [] if agreement else ['disagreement']}


def create_app(artifacts: Path = Path('artifacts'), manifest: Path = Path('data/manifest.csv')) -> FastAPI:
    app = FastAPI()
    try:
        models = load_bundle(Path(artifacts), Path(manifest))
    except Exception:  # corrupt or incompatible local artifacts must leave the app unready
        models = None
    app.state.models = models

    @app.get('/ready')
    async def ready():
        if app.state.models is None:
            return JSONResponse({'error': 'models_unavailable'}, status_code=503)
        return {'ready': True}

    @app.post('/predict')
    async def predict(request: Request):
        if app.state.models is None:
            return JSONResponse({'error': 'models_unavailable'}, status_code=503)
        try:
            payload = await read_upload(request)
        except FileTooLarge:
            return JSONResponse({'error': 'file_too_large'}, status_code=413)
        except InvalidUpload:
            return JSONResponse({'error': 'invalid_upload'}, status_code=422)
        try:
            return await run_in_threadpool(classify, payload, app.state.models)
        except InvalidWav:
            return JSONResponse({'error': 'invalid_wav'}, status_code=422)
        except Exception:
            app.state.models = None
            return JSONResponse({'error': 'models_unavailable'}, status_code=503)

    return app
