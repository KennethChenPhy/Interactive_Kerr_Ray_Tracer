"""Local encode API and static client."""

from __future__ import annotations

import base64
import io
import json
import threading
import traceback
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from PIL import Image

from .cancel import CalculationStopped, begin_job, stop_job
from .encoder import encode_image, save_image, trace_pixel_bundle
from .gpu_trace import gpu_available
from .levels import ensure_assets, load_presets
from .physics import normalize_scene

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
OUTPUT = ROOT / "output"
HOST = "0.0.0.0"
PORT = 8765
_PROGRESS_LOCK = threading.Lock()
_PROGRESS = {
    "running": False,
    "finished": True,
    "done": 0,
    "total": 1,
    "label": "idle",
}


def _set_progress(done: int, total: int, label: str, running: bool, finished: bool) -> None:
    with _PROGRESS_LOCK:
        _PROGRESS["done"] = int(done)
        _PROGRESS["total"] = max(int(total), 1)
        _PROGRESS["label"] = label
        _PROGRESS["running"] = bool(running)
        _PROGRESS["finished"] = bool(finished)


def _progress_snapshot() -> dict:
    with _PROGRESS_LOCK:
        snap = dict(_PROGRESS)
    total = max(int(snap["total"]), 1)
    snap["percent"] = 100.0 if snap["finished"] and not snap["running"] else 100.0 * snap["done"] / total
    return snap


def _progress_callback(done: int, total: int, label: str) -> None:
    _set_progress(done, total, label, running=True, finished=False)


def _png_b64(image: np.ndarray) -> str:
    arr = np.clip(np.asarray(image) * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _json_body(handler: SimpleHTTPRequestHandler) -> dict:
    length = int(handler.headers.get("Content-Length", "0"))
    if length <= 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def log_message(self, fmt, *args):
        print("[bhencoder]", fmt % args)

    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/presets":
            self._send_json({"presets": load_presets()})
            return
        if parsed.path == "/api/status":
            self._send_json({"gpu": gpu_available()})
            return
        if parsed.path == "/api/progress":
            self._send_json(_progress_snapshot())
            return
        if parsed.path == "/api/stop":
            self._stop()
            return
        if parsed.path in ("/", "/index.html"):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            payload = _json_body(self)
            if parsed.path == "/api/preview":
                self._encode(payload, mode="preview")
                return
            if parsed.path == "/api/encode":
                self._encode(payload, mode="reference")
                return
            if parsed.path == "/api/save":
                self._save(payload)
                return
            if parsed.path == "/api/bundles":
                scene = normalize_scene(payload.get("scene"))
                res = scene.resolution
                i = max(0, min(res - 1, int(payload.get("i", res // 2))))
                j = max(0, min(res - 1, int(payload.get("j", res // 2))))
                begin_job(int(payload.get("job", 0)))
                _set_progress(0, 5, "gyoto-pixel", running=True, finished=False)
                try:
                    traced = trace_pixel_bundle(
                        scene, i, j, record_path=True, progress=_progress_callback
                    )
                except CalculationStopped:
                    self._stopped()
                    return
                except Exception:
                    _set_progress(0, 1, "failed", running=False, finished=True)
                    raise
                _set_progress(5, 5, "finished", running=False, finished=True)
                self._send_json(
                    {
                        "paths": traced["paths"],
                        "i": i,
                        "j": j,
                        "resolution": res,
                        "spectrum": traced["spectrum"],
                    }
                )
                return
            if parsed.path == "/api/stop":
                job = payload.get("job")
                self._stop(None if job is None else int(job))
                return
            self._send_json({"error": "unknown endpoint"}, 404)
        except CalculationStopped:
            self._stopped()
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": str(exc)}, 500)

    def _stop(self, job=None):
        stop_job(job)
        snap = _progress_snapshot()
        if snap.get("running"):
            _set_progress(snap.get("done", 0), snap.get("total", 1), "stopped", running=False, finished=True)
        self._send_json({"stopped": True})

    def _stopped(self):
        _set_progress(0, 1, "stopped", running=False, finished=True)
        try:
            self._send_json({"error": "stopped", "stopped": True}, 409)
        except Exception:
            pass

    def _encode(self, payload, mode: str):
        scene = normalize_scene(payload.get("scene"))
        begin_job(int(payload.get("job", 0)))
        _set_progress(0, scene.resolution, "starting", running=True, finished=False)
        try:
            result = encode_image(
                scene,
                mode=mode,
                prefer_gpu=(mode != "reference"),
                progress=_progress_callback,
            )
        except CalculationStopped:
            self._stopped()
            return
        except Exception:
            _set_progress(0, 1, "failed", running=False, finished=True)
            raise
        _set_progress(result["resolution"], result["resolution"], "finished", running=False, finished=True)
        self._send_json(
            {
                "backend": result["backend"],
                "resolution": result["resolution"],
                "scene": result["scene"],
                "image": _png_b64(result["image"]),
                "output_size": result["output_size"],
                "spectrum": result["spectrum"],
            }
        )

    def _save(self, payload):
        OUTPUT.mkdir(parents=True, exist_ok=True)
        scene = normalize_scene(payload.get("scene"))
        mode = payload.get("mode", "reference")
        if mode == "reference" and scene.resolution > 64:
            mode = "preview"
        begin_job(int(payload.get("job", 0)))
        _set_progress(0, scene.resolution, "starting", running=True, finished=False)
        try:
            result = encode_image(
                scene,
                mode=mode,
                prefer_gpu=(mode != "reference"),
                progress=_progress_callback,
            )
        except CalculationStopped:
            self._stopped()
            return
        except Exception:
            _set_progress(0, 1, "failed", running=False, finished=True)
            raise
        _set_progress(result["resolution"], result["resolution"], "finished", running=False, finished=True)
        stem = payload.get("name") or "encoded"
        png = OUTPUT / f"{stem}.png"
        hit = OUTPUT / f"{stem}_hits.png"
        save_image(png, result["image"])
        hm = result["hit_map"].astype(np.float64)
        if hm.max() > 0:
            hm = hm / hm.max()
        save_image(hit, np.stack([hm, hm, hm], axis=-1))
        params = OUTPUT / f"{stem}.json"
        params.write_text(json.dumps(result["scene"], indent=2))
        self._send_json(
            {
                "png": str(png),
                "hit_map": str(hit),
                "params": str(params),
                "backend": result["backend"],
                "image": _png_b64(result["image"]),
            }
        )


def main(host: str = HOST, port: int = PORT):
    ensure_assets()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        from .gpu_trace import build_cuda_library

        build_cuda_library()
        from .gpu_trace import gpu_batch_size, gpu_device_info

        info = gpu_device_info()
        print(
            f"CUDA tracer ready on {info['arch']} with {info['sms']} SMs, "
            f"{gpu_batch_size()} rays per launch",
            flush=True,
        )
    except Exception as exc:
        print("CUDA tracer unavailable, preview will fall back to Gyoto:", exc)
    try:
        from .encoder import warm_gyoto_pool

        warm_gyoto_pool()
        from .encoder import cpu_worker_count

        print(f"Gyoto spectrum rays use {cpu_worker_count()} CPU cores", flush=True)
    except Exception as exc:
        print("Gyoto worker pool unavailable, spectrum rays stay serial:", exc)
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"Kerr Light Tracer listening on http://{host}:{port}", flush=True)
    if host in ("0.0.0.0", "::"):
        try:
            import subprocess

            listed = subprocess.check_output(["hostname", "-I"], text=True).split()
            for ip in listed:
                if ip and not ip.startswith("127."):
                    print(f"Kerr Light Tracer reachable at http://{ip}:{port}", flush=True)
        except Exception:
            pass
    httpd.serve_forever()


if __name__ == "__main__":
    main()
