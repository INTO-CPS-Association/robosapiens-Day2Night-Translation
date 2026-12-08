# RoboSAPIENS / INTO-CPS — Day-to-Night Image Translation via Inverse Rendering

**INTO-CPS RoboSAPIENS tool** for unpaired day-to-night image-to-image translation of real-world driving images, guided by inverse-rendered scene geometry, lighting and materials.

The implementation accompanies the method described in

> Stefanos Pasios and Nikos Nikolaidis, **“Enhancing Unpaired Day-to-Night Image-to-Image Translation via Inverse Rendering,”** in *Proc. 34th European Signal Processing Conference (EUSIPCO)*, 2026, pp. 616–620. [Paper (PDF)](https://eurasip.org/Proceedings/Eusipco/Eusipco2026/pdfs/0000616.pdf).

Annotated nighttime data for autonomous-driving perception is scarce, and generative day-to-night models often introduce visual artifacts and **semantic flipping**. The tool repurposes a computer-graphics-guided sim2real translation network, [Enhancing Photorealism Enhancement (EPE)](https://github.com/isl-org/PhotorealismEnhancement), for real-to-real translation: it estimates **albedo, shading, depth, surface normals and shadows** from each daytime image and passes them, as G-buffers, together with semantic labels to the translation network. In the paper, this improves visual quality (CMMD) and semantic consistency over unpaired image-to-image baselines.

https://github.com/user-attachments/assets/82f18cc2-20c2-45bb-bb60-cfbe63da6698

This repository provides a reusable **perception data-augmentation tool**: convert daytime images or videos to nighttime, export inverse-rendered datasets for training new translation models, and evaluate perception systems under changed illumination without paired day/night images.

It is the INTO-CPS version of the research implementation maintained at [stefanos50/Day2Night-Translation](https://github.com/stefanos50/Day2Night-Translation). It focuses on using the tool and preparing training data rather than reproducing every experimental comparison.

## Capabilities

| Operation | Description |
| --- | --- |
| Inverse rendering | Albedo and shading ([Intrinsic](https://github.com/compphoto/Intrinsic)), depth (MiDaS DPT-Large), surface normals (Omnidata), shadows ([MTMT](https://github.com/eraserNut/MTMT)) at a 957 × 526 working resolution |
| Semantic labels | User-provided label maps or SegFormer-B5 (Cityscapes) predictions, mapped to material classes by `labeler.py` |
| Day-to-night translation | ONNX translation model (`cs2dark.onnx`) run with CUDA ONNX Runtime |
| Video translation | Split a video into frames, translate them, and recombine them into a video |
| EPE dataset export | G-buffers, images, labels and file lists for training EPE on new target domains |
| Exported-dataset translation | Translate a previously exported dataset without repeating the inverse rendering (`infer.py`) |
| Real-time window capture | Experimental translation of a Grand Theft Auto V window towards Mapillary Vistas (`pfd2vistas.onnx`) |

## Project layout

```text
robosapiens-Day2Night-Translation/
├── configurations/
│   └── config.yaml        # mode, paths, models, devices, resolution, video and real-time settings
├── tool.py                # main entry point: inverse rendering + translation or dataset export
├── infer.py               # translation of an already exported dataset
├── labeler.py             # semantic-label to material-label mapping
├── video_splitter.py      # video → frames in images/
├── create_video.py        # translated frames → video
├── test_MT_util.py        # shadow-estimation utilities
├── name_append.py         # auxiliary file-naming utility
├── EPE_Modified/          # modified EPE components used to train the translation models
├── Intrinsic/             # intrinsic image decomposition package (installed with pip)
├── networks/              # MTMT shadow-detection network
├── utils/                 # supporting utilities
├── images/                # input daytime PNG images (two Cityscapes samples included)
├── labels/                # optional label maps with the same file names as images/
├── results/               # translated images
├── tmp/                   # intermediate inverse-rendering outputs
├── models/                # place the ONNX translation models here
├── materials/             # EUSIPCO 2026 paper
├── LICENSE
├── CITATION.cff
└── README.md
```

**Pretrained weights:** the translation and shadow-detection weights are not stored in Git. Download them from [Google Drive](https://drive.google.com/drive/folders/1cTppksDlnIXGAuThhAzBy3xDOp9ezb3p?usp=sharing) and place them as follows:

| File | Destination |
| --- | --- |
| `cs2dark.onnx`, `pfd2vistas.onnx` | `models/` |
| `iter_10000.pth`, `resnext_101_32x4d.pth` | repository root |

The MiDaS, Omnidata, SegFormer and Intrinsic weights are downloaded automatically on the first run, so internet access is needed once.

## Install

Requirements: an NVIDIA GPU with CUDA (the shadow-estimation network and the ONNX inference path run on CUDA only), [Anaconda](https://www.anaconda.com/) or Miniconda, and Python 3.8.

```bash
cd /path/to/robosapiens-Day2Night-Translation
conda create --name day2night python=3.8 -y
conda activate day2night
conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=12.1 -c pytorch -c nvidia

cd Intrinsic
pip install .
cd ..

pip install --force-reinstall cython==0.29.36
pip install --no-build-isolation git+https://github.com/lucasb-eyer/pydensecrf.git
pip install transformers==4.46.3 onnxruntime-gpu==1.19.2
pip install pygetwindow mss opencv-python natsort
conda install -y -c conda-forge openssl=3.6.2
```

`pydensecrf` is built from source and needs a C/C++ toolchain ([Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) on Windows).

## Configure the tool

All scripts read `configurations/config.yaml` through relative paths, so run them from the **repository root**.

| Field | Description |
| --- | --- |
| `tool_settings.mode` | `infer` translates images; `process` exports an EPE training dataset (default) |
| `dataset_settings.images_path`, `labels_path` | Input images and label maps (default `./images/`, `./labels/`) |
| `dataset_settings.predict_labels` | `True` predicts labels with SegFormer; `False` reads them from `labels_path` |
| `dataset_settings.processed_dataset_path` | Output of `process` mode (default `./EPE_Dataset/`) |
| `model_settings.translation_model` | ONNX translation model (default `./models/cs2dark.onnx`) |
| `model_settings.*_device` | CUDA device of each inverse-rendering model (default `cuda:0`) |
| `results_settings.translated_images_path` | Output of `infer` mode (default `./results/`) |
| `image_settings.width`, `height` | Working resolution (default 957 × 526) |
| `video_settings.video_path`, `video_fps`, `video_export_path` | Video input, frame rate and output file |
| `realtime.capture_window` | Enable real-time window capture |

Only **PNG** images are processed. Images and label maps are **resized in place** to the working resolution, so keep copies of the originals.

## 1. Translate daytime images

Place PNG images in `images/` and set `mode: infer`. If semantic annotations exist, place them in `labels/` with the same file names and set `predict_labels: False`; otherwise set `predict_labels: True` to predict them with SegFormer.

```bash
python tool.py
```

Translated images are written to `results/`, and the intermediate G-buffers of the last image to `tmp/`.

**Label conventions:** labels from other datasets may not match the material mapping. Adapt `material_from_gt_label` in `labeler.py` if needed.

## 2. Translate a video

Set `video_settings.video_path`, remove the sample images from `images/` and `results/`, and split the video into PNG frames inside `images/`:

```bash
python video_splitter.py
```

Translate the frames as in step 1, then set `video_fps` and `video_export_path` and recombine them:

```bash
python create_video.py
```

## 3. Export an EPE training dataset

The tool can export a dataset for training EPE on the inverse-rendered G-buffers, for example towards a different nighttime target domain. Place images and their label maps in `images/` and `labels/`, and set `mode: process` and `predict_labels: False`.

```bash
python tool.py
```

The output folder (`processed_dataset_path`) contains `GBuffers/`, `Images/`, `Labels/`, `data.txt` and `data.csv`. Each `data.txt` line also refers to a `Robust/` folder that the tool **does not create**: fill it with [MSeg](https://github.com/mseg-dataset/mseg-semantic) predictions of the images or, to skip MSeg, with copies of the RGB images from `Images/`. Then follow the [EPE training instructions](https://github.com/isl-org/PhotorealismEnhancement/tree/main/code); the components modified for this work are in `EPE_Modified/`.

## 4. Translate an exported dataset

To translate a dataset exported in step 3 without repeating the inverse rendering, keep `processed_dataset_path` pointing to it and run:

```bash
python infer.py
```

`infer.py` reads `Images/`, `GBuffers/` and `Labels/` from the exported dataset and writes the translated images to `results/`.

## 5. Real-time translation of a game window (optional)

`pfd2vistas.onnx` translates Grand Theft Auto V frames towards the Mapillary Vistas real-world dataset. To apply it to a running game window, set `mode: infer`, `translation_model: ./models/pfd2vistas.onnx` and `capture_window: True`, then run `python tool.py`. Press `Esc` to stop.

In the current code the `pygetwindow` and `mss` imports at the top of `tool.py` are commented out and must be enabled, and the window title is fixed to `"Grand Theft Auto V"` in `tool.py`; the `realtime.window_name` setting is not used. Window capture relies on Windows-specific utilities.

## Artifacts, configuration and limitations

Pretrained weights and datasets are excluded from Git. The inverse-rendering models are tied to CUDA devices, and the ONNX path uses CUDA I/O binding, so CPU-only execution requires source changes. Quality depends on how well the input labels match the material mapping and on the target domain of the translation model. Replicating the paper's CMMD and semantic-segmentation results also requires the original datasets and checkpoints; see the paper in `materials/` for the experimental setup.

## INTO-CPS and RoboSAPIENS context

This tool supports research on dependable perception under changing environmental conditions by:

- generating nighttime-like images from daytime inputs for data augmentation and perception assessment;
- using scene geometry, material, and illumination cues to reduce visual artifacts and unintended semantic changes;
- enabling evaluation of perception systems under changes in illumination without requiring corresponding paired day/night images.

The project is presented through the [INTO-CPS Association](https://github.com/INTO-CPS-Association) as part of the **RoboSAPIENS** (*Robotic Safe Adaptation In unprecedented Situations*) software collection.

## Attribution and license

The associated research was supported by the **RoboSAPIENS** project, funded by the European Union's Horizon Europe research and innovation programme under grant agreement **No. 101133807**.

The software is distributed under the MIT License (© 2026 Stefanos Pasios); preserve attributions and check license compatibility with any assets or third-party code added to this repository. The bundled `Intrinsic/` package keeps its own license ([`Intrinsic/LICENSE`](Intrinsic/LICENSE)), which permits **academic use only**. EPE, MTMT, the pretrained weights and external datasets are subject to their own terms. For scholarly use, cite the EUSIPCO 2026 paper above and the repository's `CITATION.cff` software citation.

### BibTeX

```bibtex
@inproceedings{pasios2026day2night,
  author    = {Stefanos Pasios and Nikos Nikolaidis},
  title     = {Enhancing Unpaired Day-to-Night Image-to-Image Translation via Inverse Rendering},
  booktitle = {Proc. 34th European Signal Processing Conference (EUSIPCO)},
  pages     = {616--620},
  year      = {2026}
}
```
