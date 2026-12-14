"""API contract tests use a stub engine; they do not validate model inference."""
import importlib
import sys
import types
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stub=types.ModuleType('app.engine')
        stub.decode_image=lambda data: data
        stub.predict=lambda *args: {'task':args[1],'predictions':[]}
        with patch.dict(sys.modules,{'app.engine':stub}):
            cls.module=importlib.import_module('app.main')
        cls.client=TestClient(cls.module.app)
    def test_health(self): self.assertEqual(self.client.get('/api/health').status_code,200)
    def test_missing_image(self): self.assertEqual(self.client.post('/api/predict').status_code,422)
    def test_reject_invalid_settings(self):
        for data in [{'task':'bad'},{'threshold':'2'},{'color':'javascript:bad'},{'preset':'unknown'}]:
            with self.subTest(data=data):
                self.assertEqual(self.client.post('/api/predict',data=data,files={'image':('x.png',b'x')}).status_code,422)
    def test_fresh_request_routes_task(self):
        for task in ['classify','segment','detect']:
            r=self.client.post('/api/predict',data={'task':task},files={'image':('x.png',b'x')})
            self.assertEqual(r.json()['task'],task)
    def test_decode_error_is_visible(self):
        with patch.object(self.module,'decode_image',side_effect=ValueError('Invalid image')):
            r=self.client.post('/api/predict',files={'image':('x.png',b'x')})
        self.assertEqual(r.status_code,422)
        self.assertEqual(r.json()['detail'],'Invalid image')
    def test_busy_returns_retryable_error(self):
        self.module.GATE.acquire(); self.module.GATE.acquire()
        try: self.assertEqual(self.client.post('/api/predict',files={'image':('x.png',b'x')}).status_code,503)
        finally: self.module.GATE.release(); self.module.GATE.release()
    def test_homepage(self): self.assertIn('Vision Studio',self.client.get('/').text)
