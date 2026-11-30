"""Serve the local interface and read uploaded spectra in Python."""

import argparse
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import signal
from urllib.parse import urlsplit
import webbrowser

if __package__:
    from .spectrum import MAX_FILE_BYTES, read_raw_spectrum
    from .calibration import calibrate_spectrum
    from .processing import select_energy_range
    from .background import subtract_background
else:
    from spectrum import MAX_FILE_BYTES, read_raw_spectrum
    from calibration import calibrate_spectrum
    from processing import select_energy_range
    from background import subtract_background

folder = Path(__file__).resolve().parent
DEFAULT_MODEL = "vit"
# Direct execution (python app/webapp.py) must also find the project's models package.
if not __package__:
    sys.path.insert(0, str(folder.parent))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        """Keep the console quiet during normal page requests."""

    def send_content(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload, status=200):
        self.send_content(json.dumps(payload, allow_nan=False).encode("utf-8"),
                          "application/json; charset=utf-8", status)

    def do_GET(self):
        pages = {
            "/": ("templates/index.html", "text/html; charset=utf-8"),
            "/static/style.css": ("static/style.css", "text/css; charset=utf-8"),
            "/static/app.js": ("static/app.js", "text/javascript; charset=utf-8"),
            "/static/campaign.js": ("static/campaign.js", "text/javascript; charset=utf-8"),
            "/static/plot.js": ("static/plot.js", "text/javascript; charset=utf-8"),
        }
        route = urlsplit(self.path).path
        if route == "/favicon.ico":
            self.send_content(b"", "image/x-icon", 204)
        elif route in pages:
            path, content_type = pages[route]
            self.send_content((folder / path).read_bytes(), content_type)
        else:
            self.send_json({"error": "Not found."}, 404)

    def do_POST(self):
        route = urlsplit(self.path).path
        if route not in ("/api/spectrum", "/api/calibrate", "/api/range", "/api/background",
                         "/api/identify", "/api/peaks", "/api/export", "/api/campaign", "/api/open-analysis"):
            self.send_json({"error": "Unknown endpoint."}, 404)
            return
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers.get("Host", ""):
            self.send_json({"error": "Upload from the local XRFAI page."}, 403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            limit = 64 * 1024 * 1024 if route == "/api/open-analysis" else MAX_FILE_BYTES
            if not 0 < size <= limit:
                self.send_json({"error": f"Please select a nonempty file up to {limit // (1024 * 1024)} MB."}, 413)
                return
            content = self.rfile.read(size)
            if len(content) != size:
                raise ValueError("Incomplete upload. Please try again.")
            if route == "/api/spectrum":
                self.send_json({"counts": read_raw_spectrum(content)})
            elif route == "/api/open-analysis":
                from app.export_analysis import read_analysis
                self.send_json(read_analysis(content))
            else:
                data = json.loads(content)
                if not isinstance(data, dict):
                    raise ValueError("Expected processing settings as a JSON object.")
                if route == "/api/export":
                    from app.export_analysis import analysis_archive
                    self.send_content(analysis_archive(data), "application/zip")
                    return
                if route == "/api/campaign":
                    from app.campaign import supervise_campaign
                    result = supervise_campaign(data)
                elif route == "/api/calibrate":
                    result = calibrate_spectrum(
                        data.get("counts"), mode=data.get("mode", "automatic"),
                        source=data.get("source", "Mo"), environment=data.get("environment", "air"),
                        references=data.get("references"),
                    )
                elif route == "/api/range":
                    result = select_energy_range(
                        data.get("counts"), data.get("energies"),
                        minimum=data.get("minimum", 1.0), maximum=data.get("maximum", 16.0),
                    )
                elif route == "/api/background":
                    result = subtract_background(
                        data.get("counts"), data.get("energies"), method=data.get("method", "snip"),
                        minimum=data.get("minimum", 1.0), maximum=data.get("maximum", 16.0),
                        snip_half_window=data.get("snip_half_window", 0.25),
                        arpls_lambda=data.get("arpls_lambda", 1e6),
                    )
                elif route == "/api/peaks":
                    from app.peaks import analyze_peaks
                    if data.get("source", "Mo") != "Mo":
                        raise ValueError("Peak proposals currently use the Mo 50 kV catalogue.")
                    result = analyze_peaks(data.get("counts"), data.get("energies"),
                        minimum=data.get("minimum",1.), maximum=data.get("maximum",16.),
                        method=data.get("method","snip"), snip_half_window=data.get("snip_half_window",.25),
                        arpls_lambda=data.get("arpls_lambda",1e6), sensitivity=data.get("sensitivity",5.),
                        manual_energies=data.get("manual_energies",[]))
                    from app.campaign import physical_states
                    from app.lines import catalogue
                    result["element_physics"] = physical_states(result["peaks"],
                        dict.fromkeys(line["element"] for line in catalogue()))
                else:
                    model = data.get("model", DEFAULT_MODEL)
                    if model not in (DEFAULT_MODEL, "cnn_experimental", "cnn_vit", "logistic"):
                        raise ValueError("Choose ViT, CNN, CNN + ViT or Logistic regression.")
                    if data.get("source", "Mo") != "Mo" or data.get("environment", "air") != "air":
                        raise ValueError("These models were trained for the Mo/Air instrument profile.")
                    # Load scientific model libraries only when identification is requested.
                    from app.identification import identify_elements
                    # Validate the complete calibrated measurement, not the corrected curve.
                    measured = select_energy_range(data.get("counts"), data.get("energies"), 1.0, 16.0)
                    result = identify_elements(data["counts"], data["energies"], model)
                    result["spectrum"] = measured
                self.send_json(result)
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except ImportError as error:
            self.send_json({"error": str(error)}, 503)
        except FileNotFoundError as error:
            self.send_json({"error": f"Required model or catalogue file is missing: {error.filename}"}, 503)


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Start the local XRFAI interface.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser automatically.")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    # Explicit handling also covers Windows Ctrl+Break and inherited console settings.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        server = LocalServer(("127.0.0.1", args.port), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE and getattr(error, "winerror", None) != 10048:
            raise
        print(f"XRFAI could not start: port {args.port} is already in use.\n"
              "Stop the existing XRFAI instance with Ctrl+C in its own terminal.\n"
              "No second server was started.", file=sys.stderr)
        return 2
    try:
        # Leaving this block closes the listening socket, including on Ctrl+C.
        with server:
            url = f"http://127.0.0.1:{server.server_port}"
            print(f"XRFAI: {url}  (Ctrl+C to stop)", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        print("\nXRFAI stopped. Server port released.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
