<h1>OracleDM: Preserving Stroke Topology in Diffusion-Based Super-Resolution for Oracle Bone Inscriptions</h1>

<b>Authors</b>:
[Shibin Wang]<sup>1</sup>
| [Beigui Li]<sup>1</sup>
| [Xinyu Zhang]<sup>1</sup>
| [Yihang Li]<sup>1</sup>
| [Lu Yu]<sup>1</sup>

<p><sup>1</sup> School of Computer and Information Engineering, Henan Normal University</p>

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue)]()
[![PyTorch 2.1.1](https://img.shields.io/badge/PyTorch-2.1.1-ee4c2c)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)]()

## 💬 At the beginning

OracleDM reconstructs a clean, solid, glyph-correct **128×128** oracle bone character from a severely degraded low-resolution image whose **effective information is only about 16×16** pixels. The design priorities follow the epigraphic requirement, in this order:

> **glyph correctness (accurate strokes) > coherent, non-merged strokes > burr removal > sharpness.**

Unlike text-image super-resolution pipelines that rely on discrete semantic tokens, OracleDM uses a **continuous, stroke-level structural representation** and a **single image-diffusion backbone**.

## ✨ Highlights

- **Topology before sharpness** — OracleDM explicitly targets stroke placement, connectivity and glyph identity, addressing structural failures that pixel-oriented super-resolution often overlooks.
- **Continuous structural conditioning** — A four-channel pack of skeleton, confidence, stroke width and appearance is extracted directly from each low-resolution input, with no discrete text tokens or fixed glyph vocabulary.
- **Decoupled geometry and appearance injection** — Two continuous encoders deliver complementary structural cues to one conditional UNet through ControlNet-style element-wise addition, without introducing a second diffusion process.
- **Progressive three-stage learning** — Structural formation, Oracle-241 glyph-identity supervision and edge refinement are optimized sequentially, while compound degradation training exposes the model to realistic blur, noise and stroke damage.
- **Condition-aware refinement** — Optional speck removal, adaptive deburring and solidification clean reconstruction artifacts while avoiding excessive truncation of fine strokes.
- **Compact and efficient** — A backbone of approximately 20.9 million parameters supports 25-step DDIM inference at guidance scale 1.0.

## 🛠️ Dependencies and installation

The code is tested with Python 3.10, PyTorch 2.1.1 and CUDA 12.1 (a CUDA-capable GPU is recommended; CPU inference works but is slow).

```bash
## Git clone this repository
git clone https://github.com/4C4247/Oracle_DM.git

## Create a new anaconda environment
conda create -n OracleDM python=3.10 -y
conda activate OracleDM

## Install PyTorch (CUDA 12.1 build)
pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121

## Install the remaining packages
pip install numpy opencv-python scikit-image tqdm pillow flask matplotlib
```

## How to train

All learning-based models use the same training data and the same compound degradation; adjust the paths in the commands to your environment.

**Stage 1 — structural formation**

```bash
python train.py --train-dir <TRAIN_DIR> --val-dir <VAL_DIR> --out-dir <STAGE1_OUT> --epochs nums --device cuda
```

**Stage 2 — glyph identity**

```bash
python train_stage2.py --train-dir <TRAIN_DIR> --val-dir <VAL_DIR> --handprint-dir <HANDPRINT_DIR> --scan-dir <SCAN_DIR> --resume <STAGE1_CKPT> --glyph-encoder <GLYPH_CKPT> --out-dir <STAGE2_OUT> --epochs nums --device cuda
```

**Stage 3 — edge refinement**

```bash
python train_stage2.py --train-dir <TRAIN_DIR> --val-dir <VAL_DIR> --handprint-dir <HANDPRINT_DIR> --scan-dir <SCAN_DIR> --resume <STAGE2_CKPT> --glyph-encoder <GLYPH_CKPT> --w-edge-roll 0.5 --out-dir <STAGE3_OUT> --epochs nums --device cuda
```

## How to inference

```bash
python generate.py
```
Google Drive (code and pretrained models): https://drive.google.com/drive/my-drive

## 📚 Datasets

Datasets:Google Drive (code and pretrained models): https://drive.google.com/drive/my-drive


## Abstract

Oracle bone inscriptions preserve early Chinese writing, but surviving rubbings are often extremely low resolution, with severe blur, noise and broken strokes. Recovering clean, glyph-correct 128 × 128 characters is ill-posed because stroke topology matters more than perceptual sharpness. We present OracleDM, a conditional diffusion model that replaces discrete text tokens with a continuous four-channel condition pack: skeleton, confidence, stroke width and appearance. These channels are extracted from low-resolution inputs and injected through two ControlNet-style encoders. A three-stage curriculum progressively addresses structural formation, glyph identity and edge refinement. On a 94-image validation subset, OracleDM achieves 19.879 dB PSNR, 0.911 SSIM and 0.909 Dice. Evaluations on 96 held-out instances and 1440 genuine rubbings further assess generalization and structural quality, while three training seeds quantify final-model variability. The results reveal soft appearance as the principal visual anchor at 16 × 16, with explicit geometric evidence providing complementary regularization for stroke placement and connectivity.

## 📊 Visual effect preview

![In-domain qualitative comparison](fig_stage_compare_redbox.png)

![Quality](fig2_qualitative_indomain.png)

## Citation

If you find this work useful, please cite the following (a BibTeX entry will be added upon publication):

```
Wang, S., Li, B., Zhang, X., Li, Y., Yu, L.
OracleDM: Preserving Stroke Topology in Diffusion-Based Super-Resolution
for Oracle Bone Inscriptions. Heritage Science (Springer Nature).
```

## License

This project is released under the MIT License.
