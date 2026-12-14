"""Exercise every API task using real pretrained weights and a sample photo.
This is an execution check, not an accuracy benchmark.
"""
import io
import json
import urllib.request
from fastapi.testclient import TestClient
from PIL import Image
from app.main import app


def main():
    url = 'https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg'
    with urllib.request.urlopen(url, timeout=60) as response:
        photo = Image.open(io.BytesIO(response.read())).convert('RGB')
    photo.thumbnail((480, 480))
    buffer = io.BytesIO()
    photo.save(buffer, format='JPEG')
    report = {}
    with TestClient(app) as client:
        for task in ('classify', 'detect', 'segment'):
            response = client.post('/api/predict', data={'task': task},
                                   files={'image': ('dog.jpg', buffer.getvalue(), 'image/jpeg')})
            assert response.status_code == 200, (task, response.text)
            result = response.json()
            assert result['task'] == task
            assert result['image'].startswith('data:image/png;base64,')
            assert result['predictions'], f'{task}: no predictions for sample photo'
            if task == 'segment':
                assert result['foreground_found'] and 'mask' in result
            report[task] = {'seconds': result['seconds'], 'predictions': result['predictions']}
    print(json.dumps({'fixture': url, 'execution_check_only': True, 'results': report}, indent=2))

if __name__ == '__main__':
    main()
