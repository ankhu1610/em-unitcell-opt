"""Loopback-only HTTP transport. No uploads, shell execution or arbitrary files."""
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
from urllib.parse import parse_qs, urlsplit

from .waveguide_routes import (
    builder_export_zip,
    builder_preview,
    get_optional_waveguide_job,
    get_waveguide_design,
    get_waveguide_results,
    list_waveguide_designs,
    start_optional_waveguide_job,
)


STATIC = Path(__file__).with_name("static")
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8"),
          "/waveguide.html": ("waveguide.html", "text/html; charset=utf-8"),
          "/waveguide.js": ("waveguide.js", "text/javascript; charset=utf-8"),
          "/waveguide.css": ("waveguide.css", "text/css; charset=utf-8")}


def make_server(service, port=8765):
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Poll requests would obscure the useful launch/progress messages.
            if args and str(args[1] if len(args) > 1 else "") not in ("200", "202"):
                super().log_message(fmt, *args)

        def _send(self, value, status=200, mime="application/json; charset=utf-8"):
            data = value if isinstance(value, bytes) else json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _local(self):
            expected = f"127.0.0.1:{self.server.server_port}"
            # Defend against DNS rebinding as well as cross-origin requests.
            if self.headers.get("Host") != expected:
                self._send({"error": "Use the printed 127.0.0.1 URL"}, 403)
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin != "http://"+expected:
                self._send({"error": "Cross-origin access is not allowed"}, 403)
                return False
            return True

        def do_GET(self):
            if not self._local():
                return
            parsed = urlsplit(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            folder = query.get("folder", [None])[0]
            try:
                if path in ASSETS:
                    filename, mime = ASSETS[path]
                    self._send((STATIC/filename).read_bytes(), mime=mime)
                elif path == "/api/bootstrap":
                    self._send({**service.bootstrap(), "csrf_token": token})
                elif path.startswith("/api/jobs/") and len(path.split("/")) == 4:
                    self._send(service.snapshot(path.rsplit("/", 1)[-1]))
                elif path == "/api/health":
                    self._send({"status": "ready"})
                elif path == "/api/waveguide/designs":
                    self._send(list_waveguide_designs(service, folder_name=folder))
                elif path == "/api/waveguide/results":
                    self._send(get_waveguide_results(service, folder_name=folder))
                elif path.startswith("/api/waveguide/design/") and len(path.split("/")) == 5:
                    name = path.rsplit("/", 1)[-1]
                    self._send(get_waveguide_design(service, name, folder_name=folder))
                elif path.startswith("/api/waveguide/builder/optional_job/") and len(path.split("/")) == 6:
                    jid = path.rsplit("/", 1)[-1]
                    self._send(get_optional_waveguide_job(jid))
                else:
                    self._send({"error": "Not found"}, 404)
            except ValueError as exc:
                self._send({"error": str(exc)}, 400)
            except KeyError:
                self._send({"error": "Unknown job"}, 404)
            except Exception:
                self._send({"error": "Cannot load local evidence; check the launcher and repository files"}, 500)

        def do_POST(self):
            if not self._local():
                return
            if not hmac.compare_digest(self.headers.get("X-Studio-Token", ""), token):
                self._send({"error": "Missing or invalid session token; reload Studio"}, 403)
                return
            try:
                if self.headers.get("Content-Type") != "application/json":
                    raise ValueError("JSON request required")
                length = int(self.headers.get("Content-Length", "0"))
                path = urlsplit(self.path).path
                max_len = 65536 if path.startswith("/api/waveguide/builder/") else 8192
                if not 0 < length <= max_len:
                    raise ValueError(f"Request body must be 1–{max_len} bytes")
                self.connection.settimeout(10)
                request = json.loads(self.rfile.read(length))
                if path == "/api/jobs":
                    self._send(service.submit(request), 202)
                elif path.startswith("/api/jobs/") and path.endswith("/cancel") and len(path.split("/")) == 5:
                    self._send(service.cancel(path.split("/")[3]))
                elif path == "/api/waveguide/builder/preview":
                    self._send(builder_preview(service, request))
                elif path == "/api/waveguide/builder/export":
                    fname, zbytes = builder_export_zip(service, request)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(zbytes)))
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(zbytes)
                elif path == "/api/waveguide/builder/optional_job":
                    self._send(start_optional_waveguide_job(service, request), 202)
                else:
                    self._send({"error": "Not found"}, 404)
            except (ValueError, TypeError) as exc:
                self._send({"error": str(exc)}, 400)
            except KeyError:
                self._send({"error": "Unknown job"}, 404)
            except RuntimeError as exc:
                self._send({"error": str(exc)}, 409)
            except Exception:
                self._send({"error": "Unable to start job; check local output permissions"}, 500)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
