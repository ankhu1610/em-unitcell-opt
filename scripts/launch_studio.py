"""Launch the local PWE Studio; no build step, hosted service or ML packages."""
import argparse
import os
from pathlib import Path
import sys
import webbrowser

# Set before importing numerical libraries; no duplicate-OpenMP safety bypass.
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT/"src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose an unprivileged port between 1024 and 65535")
    from invdes.studio.service import StudioService
    from invdes.studio.server import make_server
    print("Loading saved PWE evidence (no new simulation)...", flush=True)
    service = StudioService(ROOT)
    try:
        server = make_server(service, args.port)
    except OSError:
        service.close()
        parser.error(f"Port {args.port} is unavailable. Use --port with another port.")
    url = f"http://127.0.0.1:{args.port}"
    print(f"PWE Studio ready: {url}\nLocal only. Ctrl+C stops the server safely.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:
        print("Stopping; any active solver will exit at its next safe checkpoint.", flush=True)
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
