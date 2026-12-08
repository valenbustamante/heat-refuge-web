"""Heat Refuge Project web server: the static site plus a small prediction API.

    uvicorn server:app --port 8000

Endpoints
    GET  /api/health                  is the server up, are the models loaded
    POST /api/predict                 multipart file "file": a JPG, PNG or WebP photo
    POST /api/predict/measure         same upload, measured by segmentation, then the random forest
    POST /api/predict/measurements    JSON object with any of the 12 visual fractions (0–1)

Uploaded photos are processed in memory and never written to disk.
"""
import io
import logging
import math
import os
import threading
import time
from pathlib import Path

import torch
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from inference import VISUAL_FEATURES, HeatRefugePredictor

STATIC = Path(__file__).resolve().parent / 'static'
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000

log = logging.getLogger('heat-refuge-lab')
app = FastAPI(title='Heat Refuge Project API', version='1.0', docs_url='/api/docs', redoc_url=None)
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '2')))
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
_predictor = None
_lock = threading.Lock()
# ponytail: one segmentation at a time, because each peaks at ~3.3 GiB and two at once would exhaust a
# 4 GiB instance; concurrent uploads queue (~3.5 s each). Upgrade: a separate segmentation service.
_seg_lock = threading.Lock()


def predictor():
    global _predictor
    with _lock:
        if _predictor is None:
            _predictor = HeatRefugePredictor()
        return _predictor


@app.get('/api/health')
def health():
    return {'status': 'ok', 'upload': True, 'models_loaded': _predictor is not None}


def read_photo(file):
    """Validate an upload and return it as a PIL image, or raise an HTTP error with a clear message."""
    if file is None:
        raise HTTPException(400, 'No photo received. Send a JPG, PNG or WebP file in the "file" field.')
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, 'The uploaded file is empty.')
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'The photo is larger than 15 MB. Please upload a smaller file.')
    try:
        with Image.open(io.BytesIO(data)) as raw:
            if raw.format not in {'JPEG', 'PNG', 'WEBP'}:
                raise HTTPException(415, f'{raw.format} files are not supported. Use JPG, PNG or WebP.')
            raw.load()
            image = raw.copy()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(415, 'This file could not be read as a photo. Use a JPG, PNG or WebP file.')
    if min(image.size) < 32:
        raise HTTPException(422, 'The photo is too small. Use an image at least 32 pixels on each side.')
    return image


@app.post('/api/predict')
def predict_photo(file: UploadFile = File(None)):
    """Predict from a street-level photo: Distilled ResNet50 picks the class; the split comes from
    Soft visual Ridge on the photo's measured fractions (the same split as /api/predict/measure)."""
    image = read_photo(file)
    start = time.perf_counter()
    try:
        with _seg_lock:  # this pathway segments the photo too
            result = predictor().from_photo(image)
    except Exception:
        log.exception('Photo prediction failed')
        raise HTTPException(500, 'The model could not process this photo. Please try another one.')
    return {'pathway': 'photo', **result, 'elapsed_ms': round((time.perf_counter() - start) * 1000)}


@app.post('/api/predict/measure')
def predict_photo_measured(file: UploadFile = File(None)):
    """Measure the 12 visual fractions of a photo (UperNet-ConvNeXt segmentation), then predict
    from them (Balanced random forest + Soft visual Ridge). Unmeasurable values are null."""
    image = read_photo(file)
    start = time.perf_counter()
    try:
        with _seg_lock:
            result = predictor().measure_photo(image)
    except Exception:
        log.exception('Measured photo prediction failed')
        raise HTTPException(500, 'The model could not process this photo. Please try another one.')
    return {'pathway': 'photo_measurements', **result, 'elapsed_ms': round((time.perf_counter() - start) * 1000)}


@app.post('/api/predict/measurements')
def predict_measurements(values: dict = Body(..., examples=[{'frac_tree': 0.31, 'frac_open_sky': 0.05, 'frac_street': 0.03}])):
    """Predict from the 12 visual fractions (Balanced random forest + Soft visual Ridge)."""
    if not values:
        raise HTTPException(400, f'Send a JSON object with at least one of: {", ".join(VISUAL_FEATURES)}.')
    unknown = sorted(set(values) - set(VISUAL_FEATURES))
    if unknown:
        raise HTTPException(422, f'Unknown measurement(s): {", ".join(unknown)}. Allowed: {", ".join(VISUAL_FEATURES)}.')
    clean = {}
    for name, value in values.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise HTTPException(422, f'"{name}" must be a number between 0 and 1 (a share of the image).')
        clean[name] = float(value)
    start = time.perf_counter()
    result = predictor().from_measurements(clean)
    return {'pathway': 'measurements', **result,
            'imputed': [n for n in VISUAL_FEATURES if n not in clean],
            'elapsed_ms': round((time.perf_counter() - start) * 1000)}


@app.middleware('http')
async def revalidate_site_files(request, call_next):
    """Browsers must check for a newer page, script, style or data file on every visit (a cheap
    304 when unchanged), so a redeploy shows up at once. Photos never change and may be cached."""
    response = await call_next(request)
    if not request.url.path.startswith(('/api/', '/photos/')):
        response.headers['Cache-Control'] = 'no-cache'
    elif request.url.path.startswith('/photos/'):
        response.headers['Cache-Control'] = 'public, max-age=86400'
    return response


# Mounted last so /api/* takes precedence. html=True serves index.html at "/".
app.mount('/', StaticFiles(directory=STATIC, html=True), name='site')
