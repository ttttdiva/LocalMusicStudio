from concurrent.futures import ThreadPoolExecutor
import threading
from fastapi.testclient import TestClient
from backend.app import create_app
from backend.config import AppSettings

def test_model_load_does_not_block_health_or_ui_requests(tmp_path, monkeypatch):
    app=create_app(settings=AppSettings(output_dir=tmp_path/'outputs',log_dir=tmp_path/'logs'))
    started,release=threading.Event(),threading.Event()
    def load(*args):
        started.set();release.wait(3);return {'loaded':True}
    monkeypatch.setattr(app.state.runtime_manager,'load',load)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
        pending=pool.submit(client.post,'/api/runtime/profiles/yue2.cuda/load',json={})
        assert started.wait(2)
        try:
            healthy=pool.submit(client.get,'/api/health').result(timeout=1)
            assert healthy.status_code==200
        finally:
            release.set()
        assert pending.result(timeout=2).status_code==200
