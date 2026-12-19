"""Local GP forward preview alongside the existing PWE Studio."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
import json
import sys
import time
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from run_gp_inverse_v1 import GP, QuadratureForward, edges, np, read, sha
from invdes.studio.service import StudioService
from invdes.studio.server import make_server
from verification import GPStudioService


class ForwardModel:
    def __init__(self):
        base = ROOT / "results/response_sampling_plan_20261112_final/pwe_geometry_summary.csv"
        with base.open() as stream:
            old = list(csv.DictReader(stream))
        dev = read(ROOT / "results/atlas_pilot_40_v1/development_labels.json")["rows"]
        x = [[float(row["x1"]), float(row["x2"])] for row in old]
        x += [row["normalized_x"] for row in dev]
        spectra = []
        sources = {}
        for row in old + dev:
            record = read(row["evaluation_path"])
            if record["payload_sha256"] != QuadratureForward._payload_hash(record):
                raise ValueError("Training checkpoint integrity failure")
            spectra.append(edges(record))
            sources[row["evaluation_path"]] = sha(row["evaluation_path"])
        self.model = GP(np.asarray(x), np.asarray(spectra))
        config = read(ROOT / "configs/pure_pwe_math_inverse_v1.json")
        self.bounds = np.asarray(config["side_multiplier_bounds"]) * config["a_um"] / np.sqrt(3)
        self.metadata = dict(training_geometries=len(x), bounds_um=self.bounds.tolist(),
                             source_hashes=sources, outputs="two sampled-path band edges",
                             validation="Initial five-fold development CV: 83/84 within 0.05 GHz on both edges")

    def predict(self, sides):
        values = np.asarray(sides, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError("Enter two finite lengths in micrometres")
        if np.any(values < self.bounds[:, 0]) or np.any(values > self.bounds[:, 1]):
            raise ValueError("Lengths must lie within the displayed training bounds")
        x = (values-self.bounds[:, 0]) / np.diff(self.bounds, axis=1).ravel()
        started = time.perf_counter()
        mean = self.model.predict(x)[0]
        sd = np.sqrt(self.model.predict(x, uncertainty=True)[0])
        return dict(sides_um=values.tolist(), edges_GHz=mean.tolist(),
                    standard_deviation_GHz=sd.tolist(), signed_gap_GHz=float(mean[1]-mean[0]),
                    midpoint_GHz=float(mean.mean()), prediction_seconds=time.perf_counter()-started,
                    physics_verified=False, training_geometries=self.metadata["training_geometries"])


def serve(port):
    sys.path.insert(0, str(ROOT / "experiments/gp_inverse_product_v1"))
    from inverse import FrozenGP, propose
    inverse_model = FrozenGP(read(ROOT / "results/gp_inverse_v1/model_freeze.json"))
    model = ForwardModel()
    service = GPStudioService(ROOT, model)
    server = make_server(service, port)
    original = server.RequestHandlerClass

    class Handler(original):
        def do_GET(self):
            path = urlsplit(self.path)
            if path.path not in ("/", "/gp", "/gp.js", "/gp-integrated.js", "/api/gp", "/api/inverse", "/inverse.js", "/premium.css"):
                return super().do_GET()
            if not self._local():
                return
            if path.path in ("/inverse.js", "/premium.css"):
                filename = path.path[1:]
                mime = "text/css" if filename.endswith("css") else "application/javascript"
                return self._send(Path(__file__).with_name(filename).read_bytes(), mime=mime)
            if path.path == "/":
                html = (ROOT / "src/invdes/studio/static/index.html").read_text(encoding="utf-8")
                html = html.replace("</head>", '<script src="/gp-integrated.js" defer></script><script src="/inverse.js" defer></script><link rel="stylesheet" href="/premium.css"></head>')
                html = html.replace("Local physics · no ML", "PWE + GP forward")
                html = html.replace("Local-only · Pure physics", "Local PWE + GP predictions")
                return self._send(html.encode(), mime="text/html; charset=utf-8")
            if path.path == "/gp-integrated.js":
                return self._send(Path(__file__).with_name("integrated.js").read_bytes(),
                                  mime="application/javascript")
            if path.path in ("/gp", "/gp.js"):
                filename = "index.html" if path.path == "/gp" else "app.js"
                mime = "text/html; charset=utf-8" if path.path == "/gp" else "application/javascript"
                return self._send(Path(__file__).with_name(filename).read_bytes(), mime=mime)
            try:
                query = parse_qs(path.query)
                if not query:
                    return self._send({k:v for k,v in model.metadata.items() if k != "source_hashes"})
                if path.path == "/api/inverse":
                    target = [float(query["f1"][0]), float(query["f2"][0])]
                    rows = propose(inverse_model, target)
                    best = rows[0]
                    best["sides_um"] = (model.bounds[:, 0] + np.diff(model.bounds).ravel()*best["x"]).tolist()
                    return self._send(dict(target_edges_GHz=target, proposal=best))
                result = model.predict([float(query["l1"][0]), float(query["l2"][0])])
                # Reuse only an unchanged-geometry verification of this prediction.
                result["saved_verification"] = None
                runs = ROOT / "results/studio_runs"
                for saved_path in sorted(runs.glob("*/result.json"),
                                         key=lambda p: p.stat().st_mtime, reverse=True):
                    try:
                        saved = read(saved_path)
                        checked = saved.get("gp_verification", {}).get("prediction", {})
                        if (np.allclose(checked.get("sides_um", []), result["sides_um"], rtol=0, atol=1e-8)
                                and np.allclose(checked.get("edges_GHz", []), result["edges_GHz"], rtol=0, atol=1e-9)):
                            result["saved_verification"] = saved
                            break
                    except (OSError, ValueError, TypeError, KeyError):
                        continue
                self._send(result)
            except (KeyError, ValueError, TypeError) as error:
                self._send(dict(error=str(error)), 400)

    server.RequestHandlerClass = Handler
    print(f"Integrated Studio ready: http://127.0.0.1:{port}/", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    serve(args.port)
