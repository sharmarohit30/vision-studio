import logging
import re
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from .engine import decode_image, predict

app = FastAPI(title='Vision Studio', version='0.1.0')
GATE = threading.BoundedSemaphore(2)

@app.get('/api/health')
def health():
    return {'status': 'ok', 'models': 'loaded on first use'}

@app.post('/api/predict')
def inference(image: UploadFile = File(...), task: str = Form('segment'),
              threshold: float = Form(0.5), preset: str = Form('all'),
              effect: str = Form('transparent'), color: str = Form('#ffffff'),
              background: Optional[UploadFile] = File(None)):
    if task not in {'classify', 'detect', 'segment'} or preset not in {'all','person','pets','animals','vehicles'}:
        raise HTTPException(422, 'Invalid task or subject preset.')
    if not 0 <= threshold <= 1 or effect not in {'transparent','blur','color','replace'}:
        raise HTTPException(422, 'Invalid confidence threshold or background effect.')
    if not re.fullmatch(r'#[0-9a-fA-F]{6}', color):
        raise HTTPException(422, 'Invalid background color.')
    if not GATE.acquire(blocking=False):
        raise HTTPException(503, 'The model is busy. Please try again shortly.')
    try:
        start = time.monotonic()
        source = decode_image(image.file.read(12*1024*1024+1))
        bg = decode_image(background.file.read(12*1024*1024+1)) if background else None
        result = predict(source, task, threshold, preset, effect, color, bg)
        result['seconds'] = round(time.monotonic()-start, 2)
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logging.exception('Inference failed')
        raise HTTPException(503, 'Model unavailable. First use requires downloading pretrained weights; try again after the server finishes loading.') from exc
    finally:
        image.file.close()
        if background:
            background.file.close()
        GATE.release()

app.mount('/', StaticFiles(directory=Path(__file__).parent/'static', html=True), name='web')
