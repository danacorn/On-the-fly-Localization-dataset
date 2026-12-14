"""Serve the scene explorer on localhost and generate samples on demand."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import shutil
import tempfile
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

from .lab import RIRLab
from .scene import HERE, load_settings, render

WEB = HERE / "web"
ASSETS = re.compile(r"^/scenes/([a-z0-9]+)/((?:scene\.json)|(?:[-a-z0-9]+\.wav))$")


class SceneServer(ThreadingHTTPServer):
    def __init__(self, port, config, initial, device):
        super().__init__(("127.0.0.1", port), SceneHandler)
        self.settings = load_settings(config)
        self.base = config.parent
        self.device = device
        self.lab = RIRLab(device)
        self.previews = {"initial": initial} if initial else {}
        self.initial = "/scenes/initial/scene.json" if initial else None
        self.generated = tempfile.TemporaryDirectory(prefix="moving-scene-demo-")
        self.render_lock = Lock()

    def server_close(self):
        super().server_close()
        self.generated.cleanup()

    def generate(self, fields):
        # A form uses either an existing plan or a new scene, without the showcase edit.
        if fields.get("mode") == "plan":
            if not fields.get("plan", "").strip():
                raise ValueError("Enter a path to an on-the-fly DataPlan.")
            settings = {key: fields[key] for key in ("plan", "split", "index", "epoch")}
        else:
            scene = dict(self.settings.get("scene", {}))
            room = [float(fields[axis]) for axis in ("x", "y", "z")]
            t60, snr = float(fields["t60"]), float(fields["snr"])
            source = fields.get("source_root", "").strip() or scene.get("source_root")
            scene.update(source_root=source, duration=float(fields["duration"]), seed=int(fields["seed"]),
                         sources=[int(fields["speakers"])], room_min=room, room_max=room,
                         t60=[t60, t60], directional_snr=[snr, snr])
            settings = {"scene": scene, "noise_path": fields.get("noise_path", "").strip(),
                        "mic_positions": self.settings.get("mic_positions")}
        name = uuid4().hex
        output = Path(self.generated.name) / name
        try:
            render(settings, self.base, output, device=self.device)
        except Exception:
            shutil.rmtree(output, ignore_errors=True)
            raise
        self.previews[name] = output
        self.initial = f"/scenes/{name}/scene.json"
        return self.initial


class SceneHandler(BaseHTTPRequestHandler):
    def allowed_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def send_json(self, data, code=200):
        payload = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", len(payload))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def file(self, file):
        if not file.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(file.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", file.stat().st_size)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        with file.open("rb") as stream:
            shutil.copyfileobj(stream, self.wfile)

    def do_GET(self):
        if not self.allowed_host():
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path == "/api/state":
            self.send_json({"config": self.server.settings, "scene": self.server.initial})
        elif path == "/api/lab":
            self.send_json(self.server.lab.defaults())
        elif path == "/lab":
            self.file(WEB / "lab.html")
        elif path in {"/", "/index.html", "/style.css", "/scene.js", "/player.js",
                      "/lab.css", "/lab.js", "/lab_charts.js"}:
            self.file(WEB / (path.lstrip("/") or "index.html"))
        else:
            asset = ASSETS.fullmatch(path)
            if not asset or asset[1] not in self.server.previews:
                self.send_error(404)
                return
            self.file(self.server.previews[asset[1]] / asset[2])

    def do_POST(self):
        origin = self.headers.get("Origin")
        if not self.allowed_host() or (origin and origin != f"http://{self.headers['Host']}"):
            self.send_json({"error": "Open the scene explorer on localhost."}, 403)
            return
        routes = {
            "/api/generate": self.server.generate,
            "/api/lab/preview": self.server.lab.preview,
            "/api/lab/render": self.server.lab.render,
            "/api/lab/random": self.server.lab.random_paths,
        }
        upload = self.path == "/api/lab/speech"
        limit = 24 * 1024 * 1024 if upload else 96 * 1024
        content_type = "application/octet-stream" if upload else "application/json"
        if (not upload and self.path not in routes) or self.headers.get_content_type() != content_type:
            self.send_json({"error": "Unexpected request type for this endpoint."}, 400)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= limit:
                raise ValueError(f"Request must contain between 1 and {limit} bytes.")
            payload = self.rfile.read(length)
            if not self.server.render_lock.acquire(blocking=False):
                self.send_json({"error": "Another render is in progress."}, 409)
                return
            try:
                if upload:
                    result = self.server.lab.upload(payload)
                else:
                    fields = json.loads(payload)
                    if not isinstance(fields, dict):
                        raise ValueError("Expected scene settings.")
                    result = routes[self.path](fields)
                    if self.path == "/api/generate":
                        result = {"scene": result}
            finally:
                self.server.render_lock.release()
            self.send_json(result, 201 if upload or self.path == "/api/generate" else 200)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, MemoryError, ImportError) as error:
            self.send_json({"error": str(error)}, 400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "scene.example.json")
    parser.add_argument("--scene-dir", type=Path, help="Start with an already rendered scene bundle")
    parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    initial = args.scene_dir.resolve() if args.scene_dir else None
    if initial and not (initial / "scene.json").is_file():
        parser.error(f"No scene.json in {initial}")
    with SceneServer(args.port, args.config.resolve(), initial, args.device) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
