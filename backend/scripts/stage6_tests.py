"""Stage 6: robustness and performance tests against a running API (local or Modal).

    python scripts/stage6_tests.py <base_url> <fundus.png> [--concurrency 5] [--cold] [--out outputs/stage6_report.md]

Sections:
  A. resolutions / formats   - the given photo resized to several sizes, JPEG and PNG, odd aspect ratios
  B. invalid files           - empty, not an image, truncated, GIF/BMP, too small/large, > 10 MB, RGBA/gray/16-bit
  C. concurrent requests     - N identical requests at the same time (all must succeed; shows queueing)
  D. cold start (--cold)     - waits until the container scales down, then measures the first requests

Writes a Markdown report and prints it. Every request costs GPU time on Modal (about 0.3 s each,
plus the idle window), so a full run costs cents.
"""
import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

SCALEDOWN_WAIT_S = 120 + 45  # modal_app.SCALEDOWN_S + margin


@dataclass
class Row:
    case: str
    expected: str
    status: int | str
    total_s: float
    inference_s: float | None = None
    kb: float | None = None
    label: str = ""
    vcdr: float | None = None
    roi: str = ""

    @property
    def ok(self) -> bool:
        return str(self.status) == self.expected or (self.expected == "200" and self.status == 200)


def encode(img_bgr: np.ndarray, ext: str, params: list[int] | None = None) -> bytes:
    ok, buf = cv2.imencode(ext, img_bgr, params or [])
    if not ok:
        raise RuntimeError(f"encode {ext} failed")
    return buf.tobytes()


def resize_long_side(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = side / max(h, w)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)


def post(client: httpx.Client, base: str, case: str, data: bytes, filename: str, expected: str = "200") -> Row:
    t = time.perf_counter()
    try:
        r = client.post(f"{base}/analyze", files={"file": (filename, data)}, params={"include_images": "true"})
    except httpx.HTTPError as e:
        return Row(case, expected, f"ERR {type(e).__name__}", time.perf_counter() - t)
    total = time.perf_counter() - t
    row = Row(case, expected, r.status_code, total, kb=len(r.content) / 1024)
    if r.status_code == 200:
        body = r.json()
        row.inference_s = body["analysis"]["processing_time_ms"] / 1000
        row.label = body["label"]
        row.vcdr = body["vcdr"]
        row.roi = "yes" if body["analysis"]["roi_detected"] else "no"
    else:
        row.label = r.json().get("detail", "")[:60] if r.headers.get("content-type", "").startswith("application/json") else r.text[:60]
    return row


def resolution_cases(base_bgr: np.ndarray) -> list[tuple[str, bytes, str, str]]:
    cases = []
    for side in (256, 512, 1024, 2048):
        img = resize_long_side(base_bgr, side)
        h, w = img.shape[:2]
        cases.append((f"PNG {w}x{h}", encode(img, ".png"), "img.png", "200"))
    # Large photos come from cameras as JPEG; as PNG they would exceed the 10 MB limit.
    for side, expected in ((4096, "200"), (6000, "200"), (7900, "422")):  # 7900^2 = 62 MP > 40 MP limit
        img = resize_long_side(base_bgr, side)
        h, w = img.shape[:2]
        cases.append((f"JPEG q90 {w}x{h}", encode(img, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 90]), "img.jpg", expected))
    img = resize_long_side(base_bgr, 2048)
    h, w = img.shape[:2]
    cases.append((f"JPEG q95 {w}x{h}", encode(img, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 95]), "img.jpg", "200"))
    cases.append((f"JPEG q60 {w}x{h}", encode(img, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 60]), "img.jpg", "200"))
    # Odd aspect ratios: photo padded to 16:9 and an extreme strip.
    sq = resize_long_side(base_bgr, 1080)
    pad = (1920 - sq.shape[1]) // 2
    wide = cv2.copyMakeBorder(sq, 0, 1080 - sq.shape[0], pad, 1920 - sq.shape[1] - pad, cv2.BORDER_CONSTANT)
    cases.append(("PNG 1920x1080 (16:9, padded)", encode(wide, ".png"), "wide.png", "200"))
    strip = cv2.resize(base_bgr, (3000, 100))
    cases.append(("PNG 3000x100 (extreme strip)", encode(strip, ".png"), "strip.png", "200"))
    return cases


def invalid_cases(base_bgr: np.ndarray) -> list[tuple[str, bytes, str, str]]:
    small = resize_long_side(base_bgr, 512)
    png = encode(small, ".png")
    rgba = cv2.cvtColor(small, cv2.COLOR_BGR2BGRA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    deep = (small.astype(np.uint16) * 257)

    def pil_bytes(fmt: str) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).save(buf, format=fmt)
        return buf.getvalue()

    return [
        ("empty file", b"", "empty.png", "400"),
        ("text renamed to .png", b"just some text, not an image", "fake.png", "415"),
        ("PDF header", b"%PDF-1.7\n" + b"0" * 2000, "doc.pdf", "415"),
        ("GIF", pil_bytes("GIF"), "img.gif", "415"),
        ("BMP", pil_bytes("BMP"), "img.bmp", "415"),
        ("WebP", pil_bytes("WEBP"), "img.webp", "415"),
        ("truncated PNG (first 30%)", png[: len(png) * 3 // 10], "broken.png", "400"),
        ("too small 32x32", encode(cv2.resize(small, (32, 32)), ".png"), "tiny.png", "422"),
        ("too large 8100x80", encode(cv2.resize(small, (8100, 80)), ".png"), "huge.png", "422"),
        ("> 10 MB", b"\x89PNG\r\n\x1a\n" + np.random.default_rng(0).bytes(10 * 1024 * 1024 + 10), "big.png", "413"),
        ("PNG with alpha (RGBA)", encode(rgba, ".png"), "rgba.png", "200"),
        ("grayscale PNG", encode(gray, ".png"), "gray.png", "200"),
        ("16-bit PNG", encode(deep, ".png"), "deep.png", "200"),
    ]


def table(rows: list[Row]) -> str:
    out = ["| case | expected | status | total [s] | inference [s] | response [KB] | label / detail | vCDR | ROI |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = "✅" if r.ok else "❌"
        out.append(
            f"| {r.case} | {r.expected} | {mark} {r.status} | {r.total_s:.2f} | "
            f"{'' if r.inference_s is None else f'{r.inference_s:.2f}'} | {'' if r.kb is None else f'{r.kb:.0f}'} | "
            f"{r.label} | {'' if r.vcdr is None else f'{r.vcdr:.3f}'} | {r.roi} |"
        )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base_url")
    parser.add_argument("image", type=Path, help="a real fundus photo used to build the test variants")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--cold", action="store_true", help=f"also measure a cold start (waits {SCALEDOWN_WAIT_S} s)")
    parser.add_argument("--out", type=Path, default=Path("outputs/stage6_report.md"))
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    base = args.base_url.rstrip("/")
    base_bgr = cv2.imdecode(np.fromfile(str(args.image), dtype=np.uint8), cv2.IMREAD_COLOR)
    if base_bgr is None:
        sys.exit(f"Cannot read {args.image}")
    report = [f"# Stage 6 test report\n\nAPI: `{base}`  \nBase image: `{args.image.name}` "
              f"({base_bgr.shape[1]}x{base_bgr.shape[0]})  \nDate: {time.strftime('%Y-%m-%d %H:%M')}\n"]

    with httpx.Client(timeout=300, follow_redirects=True) as client:
        t = time.perf_counter()
        health = client.get(f"{base}/health")
        print(f"warm-up /health: {health.status_code} in {time.perf_counter() - t:.1f} s -> {health.text}")
        post(client, base, "warm-up", encode(resize_long_side(base_bgr, 512), ".png"), "w.png")  # CUDA warm-up

        print("A. resolutions / formats ...")
        rows_a = [post(client, base, c, d, f, e) for c, d, f, e in resolution_cases(base_bgr)]
        report += ["## A. Resolutions and formats\n", table(rows_a), ""]

        print("B. invalid files ...")
        rows_b = [post(client, base, c, d, f, e) for c, d, f, e in invalid_cases(base_bgr)]
        report += ["## B. Invalid and unusual files\n", table(rows_b), ""]

        print(f"C. {args.concurrency} concurrent requests ...")
        data = encode(resize_long_side(base_bgr, 2048), ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 95])
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            rows_c = list(pool.map(lambda i: post(client, base, f"parallel #{i + 1}", data, "p.jpg"), range(args.concurrency)))
        wall = time.perf_counter() - t0
        report += [f"## C. {args.concurrency} concurrent requests (2048 px JPEG)\n", table(rows_c),
                   f"\nWall time for all: **{wall:.2f} s** (sequential inference would be about "
                   f"{sum(r.inference_s or 0 for r in rows_c):.2f} s of GPU work).\n"]

        if args.cold:
            print(f"D. waiting {SCALEDOWN_WAIT_S} s for the container to scale down ...")
            time.sleep(SCALEDOWN_WAIT_S)
            t = time.perf_counter()
            h = client.get(f"{base}/health")
            cold_health = time.perf_counter() - t
            first = post(client, base, "first /analyze after cold start", data, "c.jpg")
            second = post(client, base, "second /analyze (warm)", data, "c.jpg")
            report += ["## D. Cold start\n", f"`GET /health` after scale-down: **{cold_health:.2f} s** (HTTP {h.status_code})\n",
                       table([first, second]), ""]

    all_rows = rows_a + rows_b + rows_c
    failed = [r for r in all_rows if not r.ok]
    report.append(f"## Summary\n\n{len(all_rows) - len(failed)}/{len(all_rows)} cases behaved as expected.")
    if failed:
        report.append("\nUnexpected: " + ", ".join(f"{r.case} ({r.status})" for r in failed))

    text = "\n".join(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nReport saved to {args.out}")


if __name__ == "__main__":
    main()
