"""Mobile Web Application Server for Currency Assistant.

Serves an accessible HTML5 mobile web app over Wi-Fi so users can immediately
test the currency detector using their smartphone's camera without installing anything.
Also hosts /download-apk to deliver the Android APK directly to the phone.
"""

import base64
import json
import logging
import os
import socket
from http.server import HTTPServer, BaseHTTPRequestHandler
import cv2
import numpy as np

from detector import BanknoteLocalizer
from classifier import ColorIndependentClassifier
from numeral_reader import OfflineNumeralReader
from registry import CurrencyRegistry
from fusion import DecisionFusionEngine
from stabilizer import TemporalStabilizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("MobileServer")

# Initialize detection pipeline
localizer = BanknoteLocalizer()
classifier = ColorIndependentClassifier()
numeral_reader = OfflineNumeralReader()
registry = CurrencyRegistry(currencies_dir="currencies", active_currencies=["INR"])
fusion = DecisionFusionEngine(registry=registry)
stabilizer = TemporalStabilizer(buffer_size=5, min_hits=2, min_conf=0.65)


def get_local_ip():
    """Retrieve machine local IP address for easy mobile connection."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip


class MobileRequestHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        # Suppress spammy per-frame access logs
        return

    def do_GET(self):
        if self.path in ["/", "/index.html"]:
            html_path = os.path.join(os.path.dirname(__file__), "mobile_web_app", "index.html")
            if os.path.exists(html_path):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(html_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "Index not found")

        elif self.path == "/download-apk":
            apk_path = os.path.join(os.path.dirname(__file__), "android", "app", "build", "outputs", "apk", "debug", "app-debug.apk")
            if os.path.exists(apk_path):
                self.send_response(200)
                self.send_header("Content-Type", "application/vnd.android.package-archive")
                self.send_header("Content-Disposition", "attachment; filename=\"CurrencyAssistant.apk\"")
                self.send_header("Content-Length", str(os.path.getsize(apk_path)))
                self.end_headers()
                with open(apk_path, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.send_error(404, "APK has not been built yet. Run android/build_apk.bat first.")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/detect_frame":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            try:
                payload = json.loads(body.decode("utf-8"))
                img_data = payload.get("image", "")

                if "," in img_data:
                    img_data = img_data.split(",", 1)[1]

                img_bytes = base64.b64decode(img_data)
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is None or frame.size == 0:
                    self._send_json({"status": "no_note"})
                    return

                # Stage 1: Localize
                notes = localizer.localize(frame) or []
                fused_candidates = []

                for note in notes:
                    cls_res = classifier.classify(note.crop)
                    primary_spec = registry.get("INR")
                    num_res = numeral_reader.read_numerals(note.crop, primary_spec)
                    fused = fusion.fuse(cls_res, num_res, [])

                    if fused.status in ["confirmed", "high_conf_bypass"]:
                        fused_candidates.append((fused.label, fused.confidence))

                # Stabilizer
                decision = stabilizer.update(fused_candidates)

                if decision.event == "conflict":
                    self._send_json({
                        "status": "conflict",
                        "denomination": "conflict",
                        "spoken_text": "Multiple notes detected, please show one note at a time."
                    })
                elif decision.label:
                    spoken = registry.format_spoken_text(decision.label, "en")
                    _, denom = registry.parse_label(decision.label)
                    self._send_json({
                        "status": "confirmed",
                        "denomination": denom or "",
                        "label": decision.label,
                        "spoken_text": spoken
                    })
                else:
                    self._send_json({"status": "searching"})

            except Exception as e:
                logger.error("Error processing mobile frame: %s", e)
                self._send_json({"status": "error", "message": str(e)})
        else:
            self.send_error(404)

    def _send_json(self, data):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))


def main():
    port = 8000
    server_address = ("0.0.0.0", port)
    httpd = HTTPServer(server_address, MobileRequestHandler)
    local_ip = get_local_ip()

    print("\n" + "=" * 60)
    print("  📱 CURRENCY ASSISTANT MOBILE SERVER ACTIVE")
    print("=" * 60)
    print(f"  To test on your smartphone right now:")
    print(f"  1. Ensure phone & PC are on the same Wi-Fi network.")
    print(f"  2. Open Chrome/Safari on your phone and visit:")
    print(f"       http://{local_ip}:{port}")
    print(f"  3. Grant camera permission to start scanning!")
    print(f"  (Also at: http://localhost:{port})")
    print("=" * 60 + "\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down mobile server.")
        httpd.server_close()


if __name__ == "__main__":
    main()
