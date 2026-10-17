"""Modal deployment: the FastAPI app from `app/main.py` on a NVIDIA T4 GPU.

    modal serve backend/modal_app.py      # temporary dev URL with hot reload
    modal deploy backend/modal_app.py     # permanent public URL
    modal run backend/modal_app.py::bench --image-path fundus.png   # time / VRAM / RAM benchmark

The checkpoints are NOT part of the image: they live in the Modal Volume `glaucoma-models`
(created and filled once with `modal volume put`, see backend/README.md) and are mounted at /models.
"""
import json
import os
from pathlib import Path

import modal

GPU = "T4"
MODELS_DIR = "/models"
SCALEDOWN_S = 120   # container stays warm this long after the last request, then shuts down
MAX_CONTAINERS = 1  # cost cap: never more than one GPU container
TIMEOUT_S = 300

# Browser origins allowed to call the API (CORS). Add the production frontend URL here (e.g. the Vercel
# domain) and redeploy. CORS only controls browsers; it is not an access-control mechanism (see technology.md).
FRONTEND_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://glaucoma-detector-rust.vercel.app",  # production frontend (Vercel)
]
# Optional regex for Vercel preview deployments, e.g. r"^https://<your-project>(-[a-z0-9-]+)?\.vercel\.app$"
FRONTEND_ORIGIN_REGEX = os.environ.get("GLAUCOMA_CORS_ORIGIN_REGEX", "")

# Named `app` because the Modal CLI looks for that name. It does not clash with our `app` package:
# imports inside the functions below resolve through sys.modules, not through this variable.
app = modal.App("glaucoma-ai")

# Fails with a clear error at deploy time if the Volume has not been created yet.
models_volume = modal.Volume.from_name("glaucoma-models")

# Versions pinned to the ones used and verified locally (see backend/requirements.txt).
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")  # ultralytics pulls in the non-headless OpenCV
    .pip_install(
        "torch==2.14.1",
        "torchvision==0.29.1",
        "timm==1.0.30",
        "segmentation-models-pytorch==0.5.0",
        "ultralytics==8.4.180",
        "opencv-python-headless",
        "numpy==2.5.2",
        "pillow==12.3.0",
        "fastapi==0.143.3",
        "python-multipart==0.0.32",
        "pydantic==2.14.1",
    )
    .env(
        {
            "GLAUCOMA_MODELS_DIR": MODELS_DIR,
            "GLAUCOMA_CORS_ORIGINS": ",".join(FRONTEND_ORIGINS),
            "GLAUCOMA_CORS_ORIGIN_REGEX": FRONTEND_ORIGIN_REGEX,
        }
    )
    .add_local_python_source("app")
)


@app.cls(
    image=image,
    gpu=GPU,
    volumes={MODELS_DIR: models_volume},
    min_containers=0,  # scale to zero: no GPU cost while nobody uses the app
    max_containers=MAX_CONTAINERS,
    scaledown_window=SCALEDOWN_S,
    timeout=TIMEOUT_S,
)
@modal.concurrent(max_inputs=4)  # /health and queued requests are not blocked; inference itself is serialized by a lock
class Api:
    @modal.enter()
    def load_models(self):
        """Runs once per container start (this is the cold-start cost): loads all 5 models onto the GPU."""
        from app.main import app as fastapi_app
        from app.pipeline import GlaucomaPipeline
        from app.services import AnalysisService

        fastapi_app.state.analysis_service = AnalysisService(GlaucomaPipeline())
        self.fastapi_app = fastapi_app

    @modal.asgi_app()
    def web(self):
        return self.fastapi_app


@app.function(
    image=image,
    gpu=GPU,
    volumes={MODELS_DIR: models_volume},
    timeout=900,
)
def benchmark(image_bytes: bytes, runs: int = 5) -> dict:
    """Measures model loading time, per-image latency, peak VRAM and peak RAM on the real GPU."""
    import resource
    import time

    import torch

    def rss_mb() -> float:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
        return float("nan")

    report: dict = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "runs": runs}
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
    report["vram_total_mb"] = round(total_vram_mb)

    t0 = time.perf_counter()
    from app.pipeline import GlaucomaPipeline

    pipeline = GlaucomaPipeline()
    torch.cuda.synchronize()
    report["model_load_s"] = round(time.perf_counter() - t0, 2)
    report["vram_after_load_mb"] = round(torch.cuda.memory_allocated() / 1024**2)
    report["ram_after_load_mb"] = round(rss_mb())

    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        pipeline.run_on_bytes(image_bytes)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)

    report["first_run_s"] = round(times[0], 3)  # includes CUDA/cuDNN warm-up
    warm = times[1:] or times
    report["warm_run_s"] = {"mean": round(sum(warm) / len(warm), 3), "min": round(min(warm), 3), "max": round(max(warm), 3)}
    report["vram_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2)
    report["vram_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024**2)
    report["vram_peak_percent_of_total"] = round(100 * torch.cuda.max_memory_reserved() / 1024**2 / total_vram_mb, 1)
    report["ram_peak_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)  # KB on Linux
    return report


@app.local_entrypoint()
def bench(image_path: str, runs: int = 5):
    """`modal run backend/modal_app.py::bench --image-path fundus.png --runs 5`"""
    report = benchmark.remote(Path(image_path).read_bytes(), runs)
    print(json.dumps(report, indent=2))
