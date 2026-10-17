# Backend — Glaucoma pipeline + REST API

## Stage 1 — refactor of `e2e.ipynb`

The notebook's single cell is now split into plain Python modules:

| Responsibility        | Module                              | Notebook counterpart                                 |
|-----------------------|-------------------------------------|------------------------------------------------------|
| Paths & constants     | `app/config.py`                     | section 2 (paths, `MEAN`/`STD`, thresholds)          |
| Model architectures   | `app/models/architectures.py`       | `Glaucoma2ClassModel`, `smp.Unet`, `smp.UnetPlusPlus` |
| Model loading         | `app/models/loader.py`              | section 3 (`torch.load`, `load_state_dict`)          |
| Preprocessing / ROI   | `app/pipeline/preprocessing.py`     | KROK 1 + resize/normalization                        |
| Segmentation + vCDR   | `app/pipeline/segmentation.py`      | KROK 2, KROK 3                                       |
| Classification        | `app/pipeline/classification.py`    | KROK 4, 5, 6                                         |
| Grad-CAM              | `app/pipeline/gradcam.py`           | `GradCAM` class, KROK 7                              |
| Visualization         | `app/pipeline/visualization.py`     | `overlay_cam`, disc/cup overlay, KROK 8 (figure)     |
| Returned result       | `app/pipeline/result.py`            | the returned `dict` (+ JSON / base64 images for API) |
| Orchestration         | `app/pipeline/pipeline.py`          | `diagnose_glaucoma_pipeline()`                       |

Usage from Python:

```python
from app.pipeline import GlaucomaPipeline

pipeline = GlaucomaPipeline()               # loads all 5 models once
result = pipeline.run_on_path("fundus.png") # or run_on_bytes(uploaded_bytes)
print(result.to_dict())                     # JSON-ready dict (add include_images=True for base64 PNGs)
```

Models are read from `<repo>/models/` by default. Set the env variable `GLAUCOMA_MODELS_DIR`
to use another folder. Expected file names:
`yolo-roi-v1.pt`, `vessel_segmentation_model.pth`, `segmentation_model_on_ORIGA.pth`,
`glaucoma_detection.pth`, `glaucoma_grading.pth`.

Intentional differences from the notebook (they do not change results):
- a missing U-Net / UNet++ checkpoint raises an error (the notebook silently used random weights),
- Grad-CAM hooks are removed after each call (the notebook added new hooks on every image),
- images are read with `np.fromfile` + `cv2.imdecode`, because `cv2.imread` fails on Windows
  paths with non-ASCII characters (e.g. `Inżynierka`).

---

## Stage 2 — REST API (FastAPI)

| Layer                 | Module                              |
|-----------------------|-------------------------------------|
| App, lifespan, CORS   | `app/main.py`                       |
| Endpoints             | `app/api/routes.py`                 |
| Response models       | `app/schemas/analysis.py`           |
| Upload validation     | `app/services/image_validation.py`  |
| Inference + timing    | `app/services/analysis.py`          |

Endpoints:
- `GET /health` → `{"status": "ok", "models_loaded": true, "device": "cpu"}`
- `POST /analyze` (multipart, field `file`; optional query `include_images=false`) → JSON with
  `label`, `verdict`, `vcdr`, `probabilities`, `roi_box`, `images` (base64 PNG), `analysis`, `disclaimer`.

Errors: `400` empty/corrupted file, `413` > 10 MB, `415` not JPG/PNG (checked by content, not the
file extension), `422` missing file or image < 64 px / > 8000 px, `500` inference error,
`504` analysis took longer than `GLAUCOMA_ANALYSIS_TIMEOUT_S` (default 120 s).

Models are loaded once at startup (~10–20 s on CPU). Requests are processed one at a time.

Environment variables: `GLAUCOMA_MODELS_DIR`, `GLAUCOMA_DEVICE`, `GLAUCOMA_ANALYSIS_TIMEOUT_S`,
`GLAUCOMA_CORS_ORIGINS` (comma-separated, default `http://localhost:5173,http://127.0.0.1:5173`).

### Run the API

From the `backend` folder (after installing `requirements.txt`):

```bash
..\.venv\Scripts\python -m uvicorn app.main:app --reload
```

Wait for `Application startup complete`, then open **http://127.0.0.1:8000/docs**.

In PyCharm: *Run → Edit Configurations… → + → Python*, switch *script* to **module**, set
*Module name* `uvicorn`, *Parameters* `app.main:app --reload`, *Working directory* `...\Glaucoma-Detector\backend`.

### Test in Swagger UI

1. Open `POST /analyze`, then click **Try it out**.
2. In `file`, click **Choose File** and pick a fundus photo (JPG/PNG).
3. Optionally set `include_images` to `false`. Without images the JSON is short and easy to read in Swagger.
4. Click **Execute**. The JSON appears under *Responses*, and the response models are listed under *Schemas*.

The same request from a terminal:

```bash
curl -X POST "http://127.0.0.1:8000/analyze?include_images=false" -F "file=@D:/path/to/fundus.png"
```

### Automated tests

```bash
..\.venv\Scripts\python -m pip install -r requirements-dev.txt
```
```bash
..\.venv\Scripts\python -m pytest
```

The tests use synthetic images and the real models. They check the API contract (status codes,
response shape, validation), not the medical correctness of predictions.

---

## Option A — local, in PyCharm (CPU)

1. **Open the project**: *File → Open…* → select the repo folder `Glaucoma-Detector`.
2. **Interpreter**: *Settings → Project → Python Interpreter → Add Interpreter → Add Local
   Interpreter → Virtualenv → Existing* → choose `Glaucoma-Detector\.venv\Scripts\python.exe`.
   (If `.venv` doesn't exist yet, pick *New* instead, then install the packages from step 3.)
3. **Install packages** (PyCharm terminal, `Alt+F12`, from the repo root):

   ```bash
   .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```
   ```bash
   .venv\Scripts\python -m pip install -r backend\requirements.txt
   ```
   If you have an NVIDIA GPU, use the CUDA index URL from pytorch.org instead of `/whl/cpu`.
4. **Mark `backend` as Sources Root**: right-click the `backend` folder → *Mark Directory as →
   Sources Root*. This makes `from app...` imports resolve in the editor.
5. **Models**: make sure all 5 files are in `Glaucoma-Detector\models\`.
6. **Run the pipeline** on an image:
   - right-click `backend/scripts/run_pipeline.py` → *Run*. It fails the first time (no image
     argument) — that's expected; it creates a run configuration.
   - *Run → Edit Configurations… → run_pipeline*:
     - *Script parameters*: `"D:\path\to\fundus.png" --out outputs`
     - *Working directory*: `...\Glaucoma-Detector\backend`
   - Run again. The JSON result is printed in the console and the 5-panel report is saved in
     `backend/outputs/<image>_report.png` (add `--show` to open the figure window).
7. **Verify against the notebook** — same steps with `backend/scripts/compare_with_notebook.py`,
   *Script parameters*: a few image paths, e.g.
   `"D:\data\early\100.png" "D:\data\normal\5.png" "D:\data\gamma_0008.png"`.
   Every check should print `[OK]`, ending with `N/N images identical to the notebook.`

Equivalent terminal commands (from `backend/`):

```bash
..\.venv\Scripts\python scripts\run_pipeline.py "D:\path\to\fundus.png"
```
```bash
..\.venv\Scripts\python scripts\compare_with_notebook.py "D:\path\to\img1.png" "D:\path\to\img2.png"
```

CPU inference takes a few seconds per image — fine for development and for this verification.

---

## Option B — Google Colab (GPU)

*Runtime → Change runtime type → T4 GPU*, then run these cells.

**1. Get the code.** The `backend/` folder must be pushed to GitHub (branch `app`) first.
For a private repo, use a GitHub personal access token in the URL
(`https://<TOKEN>@github.com/...`) or upload the repo folder to Drive and `%cd` into it instead.

```python
!git clone -b app https://github.com/MateuszDobry/Glaucoma-Detector.git
%cd /content/Glaucoma-Detector/backend
!pip install -q -r requirements.txt
```

**2. Models.** If all 5 checkpoints are in the repo's `models/` folder, nothing to do. Otherwise
put them in one Drive folder **with the file names listed above** and point the pipeline to it:

```python
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ["GLAUCOMA_MODELS_DIR"] = "/content/drive/MyDrive/glaucoma_data/models"
```

**3. Run the pipeline** (either as a script…)

```python
!python scripts/run_pipeline.py "/content/drive/MyDrive/glaucoma_data/processed_data/early_glaucoma/100.png"
```

**…or from Python, to see the figure inline:**

```python
import sys; sys.path.insert(0, "/content/Glaucoma-Detector/backend")
from app.pipeline import GlaucomaPipeline
from app.pipeline.visualization import render_report

pipeline = GlaucomaPipeline()
result = pipeline.run_on_path("/content/drive/MyDrive/glaucoma_data/processed_data/early_glaucoma/100.png")
print(result.to_dict())
render_report(result);
```

**4. Verify against the notebook** (`--notebook` defaults to `../codes/e2e.ipynb` from the repo):

```python
!python scripts/compare_with_notebook.py \
    "/content/drive/MyDrive/glaucoma_data/processed_data/early_glaucoma/100.png" \
    "/content/drive/MyDrive/glaucoma_data/processed_data/normal/1.png"
```

Pick test images that cover all three outcomes (Normal, Early, Advanced) and both input types
(full fundus photo → YOLO crops it; small pre-cropped ROI ≤ 400 px → YOLO is skipped).

---

## Stage 3 — Modal (GPU T4)

Files: `modal_app.py` (image, Volume mount, T4, ASGI endpoint, benchmark), `scripts/modal_latency.py`
(client-side latency test). The checkpoints are not in the image - they live in the Modal Volume
`glaucoma-models`, mounted at `/models`. Models are loaded once per container start; the container
scales to zero (`min_containers=0`), is capped at one GPU container (`max_containers=1`) and shuts
down 120 s after the last request.

Run everything from the **repo root** in PowerShell. Set UTF-8 first (the path contains `ż`):

```powershell
$env:PYTHONUTF8 = "1"
```

1. **Account**: sign up at https://modal.com (GitHub/Google).
2. **Log in the CLI** (opens the browser, stores a token in `~/.modal.toml`):
   ```powershell
   .venv\Scripts\modal setup
   ```
3. **Create the Volume and upload the 5 checkpoints** (once):
   ```powershell
   .venv\Scripts\modal volume create glaucoma-models
   .venv\Scripts\modal volume put glaucoma-models models\yolo-roi-v1.pt /yolo-roi-v1.pt
   .venv\Scripts\modal volume put glaucoma-models models\vessel_segmentation_model.pth /vessel_segmentation_model.pth
   .venv\Scripts\modal volume put glaucoma-models models\segmentation_model_on_ORIGA.pth /segmentation_model_on_ORIGA.pth
   .venv\Scripts\modal volume put glaucoma-models models\glaucoma_detection.pth /glaucoma_detection.pth
   .venv\Scripts\modal volume put glaucoma-models models\glaucoma_grading.pth /glaucoma_grading.pth
   .venv\Scripts\modal volume ls glaucoma-models
   ```
4. **Spending limit**: in the Modal dashboard set a workspace spend limit and usage alerts
   (Settings → Usage & Billing; tab names may differ).
5. **Dev run** (temporary URL, hot reload; the first image build takes several minutes):
   ```powershell
   .venv\Scripts\modal serve backend\modal_app.py
   ```
   Open `<printed URL>/docs` and test `POST /analyze` in Swagger.
6. **Deploy** (permanent URL):
   ```powershell
   .venv\Scripts\modal deploy backend\modal_app.py
   ```
7. **Benchmark on the real GPU** (model load time, per-image time, peak VRAM and RAM):
   ```powershell
   .venv\Scripts\modal run backend\modal_app.py::bench --image-path "D:\path\to\fundus.png" --runs 5
   ```
8. **Cold vs warm latency** of the deployed endpoint (wait > 2 min after the last request first):
   ```powershell
   .venv\Scripts\python backend\scripts\modal_latency.py https://<workspace>--glaucoma-ai-api-web.modal.run "D:\path\to\fundus.png"
   ```
9. **Real cost**: Modal dashboard → Apps → `glaucoma-ai` (usage per function) and the billing page.
   Cost per request ≈ GPU seconds (cold start + inference + 120 s idle window) x the T4 price from modal.com/pricing.
10. **Stop the deployment**: `.venv\Scripts\modal app stop glaucoma-ai`.

---

## Stage 4 — Frontend

See `frontend/README.md`. The React app calls `GET /health` on load and `POST /analyze` for the analysis;
the local dev server (`http://localhost:5173`) is allowed by the default CORS settings.

---

## Stage 5 — Deployment (Vercel + Modal)

Frontend on Vercel, backend on Modal (already deployed in stage 3).

1. **Push** the branch with `frontend/` to GitHub (or use the Vercel CLI, see below).
2. **Vercel**: *Add New → Project → import the repo*. Settings:
   - Root Directory: `frontend` (Framework Preset: Vite is detected, build `npm run build`, output `dist`),
   - Environment Variables (Production and Preview): `VITE_API_URL` = `https://<workspace>--glaucoma-ai-api-web.us-east.modal.run`,
   - Production Branch: the branch you deploy from (Settings → Git).
   - Without GitHub: from `frontend/` run `npx vercel`, then `npx vercel env add VITE_API_URL production`, then `npx vercel --prod`.
3. **CORS on Modal**: put the Vercel URL into `FRONTEND_ORIGINS` in `backend/modal_app.py` (and optionally a preview regex
   in `GLAUCOMA_CORS_ORIGIN_REGEX`), then redeploy: `.venv\Scripts\modal deploy backend\modal_app.py`.
4. **Check** in the browser: the header shows "Waking up server…" then "Server ready", and an analysis returns a report.
   If the browser console shows a CORS error, the origin in step 3 does not match exactly (scheme + host, no trailing slash).

`VITE_*` variables are embedded at build time, so changing `VITE_API_URL` requires a redeploy on Vercel.
