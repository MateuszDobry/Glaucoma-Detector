"""Measures end-to-end latency of the deployed API (cold vs warm start).

    python scripts/modal_latency.py https://<workspace>--glaucoma-ai-api-web.modal.run fundus.png [--runs 4]

Cold start test: wait longer than SCALEDOWN_S (120 s, see modal_app.py) after the last request
so the container has shut down, then run this script. The first request includes booting the
container and loading the models; the following ones are warm.
"""
import argparse
import sys
import time
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_url")
    parser.add_argument("image", type=Path)
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--no-images", action="store_true", help="skip base64 images (smaller response)")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    base = args.base_url.rstrip("/")
    data = args.image.read_bytes()
    params = {"include_images": "false"} if args.no_images else {}

    # Modal answers long requests with redirects, so redirects must be followed.
    with httpx.Client(timeout=300, follow_redirects=True) as client:
        t = time.perf_counter()
        r = client.get(f"{base}/health")
        print(f"GET /health   {r.status_code}  {time.perf_counter() - t:6.2f} s  (cold start if the container was off)  {r.text}")

        for i in range(1, args.runs + 1):
            t = time.perf_counter()
            r = client.post(f"{base}/analyze", files={"file": (args.image.name, data)}, params=params)
            total = time.perf_counter() - t
            if r.status_code != 200:
                print(f"POST /analyze #{i}  HTTP {r.status_code}: {r.text[:200]}")
                continue
            body = r.json()
            server_ms = body["analysis"]["processing_time_ms"]
            print(
                f"POST /analyze #{i}  200  total {total:6.2f} s | inference {server_ms / 1000:5.2f} s | "
                f"{len(r.content) / 1024:7.0f} KB | {body['analysis']['device']} | {body['verdict']}"
            )


if __name__ == "__main__":
    main()
