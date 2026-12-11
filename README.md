<div align="center">

# Image Restoration and Face-to-Sketch GAN

**Three generative-vision models behind one app: restore damaged photos, route them by corruption type, and turn a face into a pencil sketch. Tuned with Optuna, exported to ONNX, served with FastAPI + Docker + React.**

![Python](https://img.shields.io/badge/python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Optuna%20%2B%20W%26B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-verified%20parity-005CED?style=flat-square&logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Docker%20Compose-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-Vite-61DAFB?style=flat-square&logo=react&logoColor=black)

<img src="artifacts/corruption_sanity_check.png" width="78%" alt="Three corruption types applied to Oxford-IIIT Pet photos next to the clean target">

*The three corruptions the models learn to undo: salt-and-pepper noise, Gaussian blur and occlusion.*

</div>

## At a glance

| Model | What it does | Test result |
|---|---|---|
| **Universal restorer** | One autoencoder (30.8M parameters) undoes noise, blur and occlusion | Mean **SSIM 0.897**, L1 0.027 over **36,690** restorations |
| **Corruption classifier** | Names the corruption so the image can be routed to a specialist | **99.2% accuracy**, 0.987 macro-F1 (290 of 36,690 test images misrouted) |
| **Hard-routed specialists** | Three small autoencoders, one per corruption | SSIM 0.763: **worse than the universal model**, reported as is |
| **Face-to-sketch generator** | Style-conditioned U-Net + PatchGAN on FS2K | L1 0.223, SSIM 0.463 over 1,045 pairs |

- **Engineering, not just notebooks.** Optuna searches for every model, W&B tracking, ONNX export with verified parity (max absolute difference below 6e-6 against PyTorch), a FastAPI backend, a React front end and Docker Compose.
- **Reproducible evaluation.** Official Oxford-IIIT Pet train/test splits, and seeded, replayable corruption manifests so every model sees identical test damage.
- **Honest scope.** Task 3 (a soft mixture-of-experts) is out of scope and not claimed.

## The app

<div align="center">
<img src="screenshots/ui_task1.png" width="49%" alt="Universal restoration workspace: input, restored image, error heatmap, SSIM, L1, PSNR and latency">
<img src="screenshots/ui_task4.png" width="49%" alt="Face-to-sketch workspace: portrait in, style-conditioned sketch out">
</div>

*Left: restoration with live SSIM, L1, PSNR and latency. Right: face-to-sketch with three selectable styles. Portraits are from public datasets.*

## Results

### Universal restoration beat specialist routing

Routing is accurate (99.2%), yet the specialists restore worse than one shared model: routed SSIM is 0.763 against 0.897. The cause was not isolated in this project.

| Condition | Universal SSIM | Hard-routed SSIM |
|---|---|---|
| Overall | **0.897** | 0.763 |
| Gaussian blur (average of severities) | 0.904 | 0.777 |
| Salt-and-pepper (average of severities) | 0.935 | 0.759 |
| Occlusion (average of severities) | 0.833 | 0.676 |

<div align="center">
<img src="backend/app/assets/experiments/task1/grid_representative.png" height="520" alt="Universal restoration: clean target, corrupted input, reconstruction, error map">
&nbsp;
<img src="backend/app/assets/experiments/task2/grid_predicted.png" height="520" alt="Hard-routed restoration: visibly blurrier output">
</div>

*Left: universal model, median sample per corruption group. Right: hard-routed specialists, predicted routing.*

The hardest cases are high-severity occlusion (universal SSIM 0.754) and high-severity blur (0.845); the failure grids are in `backend/app/assets/experiments/task1/grid_failures.png`.

### Face-to-sketch (FS2K)

| Style | L1 | SSIM | n |
|---|---|---|---|
| Style 1 | 0.167 | 0.497 | 618 |
| Style 2 | 0.323 | 0.393 | 381 |
| Style 3 | 0.136 | 0.578 | 46 |
| **Overall** | **0.223** | **0.463** | **1,045** |

L1 and SSIM measure similarity to a paired sketch, not perceptual quality, and the style groups are unequal in size (Style 3 has 46 images).

## How it works

```
Oxford-IIIT Pet 128x128 -> seeded corruption manifests (clean / salt-pepper / blur / occlusion)
   |
   |-- Task 1: universal autoencoder (weighted L1 + SSIM loss, vector bottleneck, skip connections)
   |-- Task 2: CNN classifier -> hard routing -> specialist autoencoder
FS2K photo+sketch pairs
   '-- Task 4: U-Net generator + PatchGAN discriminator, style embedding, L1 + adversarial loss

All models -> ONNX (parity-checked) -> FastAPI (/api/universal, /api/hard-routing, /api/face-to-sketch)
                                    -> React workspace: upload, corrupt, restore, compare metrics, download
```

Key design choices:

- **Alpha-independent search objective.** Optuna ranks restoration trials by `0.5 * L1 + 0.5 * (1 - SSIM)`, so trials that train with different L1/SSIM loss weights are compared fairly.
- **Replayable evaluation.** Validation and test corruptions are stored as manifests (`data/manifests/`), generated once, and never silently regenerated.
- **Tests.** The unit tests in `tests/` cover the corruptions and dataset, losses, the autoencoder, training and the Optuna study.

## Run the app

Trained ONNX weights are not stored in this repository (they are large); export them with the notebooks (below) into `results/`, then:

```bash
docker-compose up --build        # backend :8000, React app :5173
```

Compose mounts `results/task1`, `results/task2/onnx/onnx` and `results/task4/models` as the model folders. API docs are served at `http://localhost:8000/docs`.

## Reproduce

```bash
# Data pipeline and manifests (Oxford-IIIT Pet, official splits)
python3 -m pip install -r requirements.txt
PYTHONPATH=src python3 scripts/prepare_pet_data.py --download
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/visualize_pet_corruptions.py
```

| Task | Where |
|---|---|
| Task 1, universal restoration | `notebooks/Task1.ipynb`, `src/task1/` (Optuna, final training, evaluation, ONNX export) |
| Task 2, classifier and specialists | `notebooks/Task2*.ipynb`, `src/task2/` |
| Task 4, face-to-sketch | `notebooks/task4_colab_workflow.ipynb` or `src/task4_face2sketch/` (`optuna_search.py`, `train.py`, `evaluate.py`, `export_onnx.py`) |

GAN training is heavy; the Colab and Kaggle notebooks run the full workflow (audit, Optuna search, training, evaluation, ONNX export).

## Documents

- IEEE-format report: LaTeX source and PDF in `report/`
- UI design system: `DESIGN.md`; task plan: `task4_plan.md`
- Result files behind every number: `backend/app/assets/experiments/`

## Credits

Oxford-IIIT Pet Dataset (Parkhi et al., CC BY-SA 4.0). FS2K: Fan et al., *Facial-Sketch Synthesis: A New Challenge*, 2022. Face-to-sketch follows the pix2pix recipe (Isola et al., CVPR 2017). AI-assisted tools were used for code navigation, the front end, debugging and drafting; the report documents this.
