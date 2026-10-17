# Backend — Glaucoma pipeline (Stage 1: refactor of `e2e.ipynb`)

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
