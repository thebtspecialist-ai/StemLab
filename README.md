# StemLab — Offline Instrument Recognition & Separation


---

## Author

Blesso_125
- GitHub: Blesso_125(https://github.com/Blesso_125)
- Email: muherezablesso@gmail.com
- Project: [StemLab](https://github.com/thebtspecialist/stem-lab)

Built and tested on a Dell Latitude 3330 (i3-3217U, 4 GB RAM, Windows 8.1).

![Python](https://img.shields.io/badge/python-3.8-blue)
![Status](https://img.shields.io/badge/status-paused%20at%20Stage%202-yellow)
![Platform](https://img.shields.io/badge/platform-Windows%208.1%20%7C%2010%20%7C%2011-lightgrey)

Offline AI audio tool for **instrument recognition** and **stem separation**,
built for a live band / PA context. The system receives a mixed audio signal
from an analogue mixer through a USB audio interface, recognizes instruments,
and separates the mix into stems. Everything runs **offline** after a one-time
model download.

> **Status:** Paused at Stage 2 (work in progress). Contributions welcome —
> see the [Roadmap](#roadmap-for-contributors).

---

## Quick specs

| | Minimum | Recommended | Best |
|---|---|---|---|
| CPU | Any x86-64 | 8th-gen i7+ | 8+ core |
| RAM | 4 GB | 16 GB | 32 GB |
| GPU | Not required | GTX 1060 6 GB+ | RTX 3060 8 GB+ |
| Storage | Several GB | SSD | NVMe 50 GB+ |
| Real-time separation | ❌ | ✅ | ✅ |

> **Tested on:** Dell Latitude 3330 — Intel Core i3-3217U @ 1.80 GHz,
> 4 GB RAM, Intel HD Graphics 4000, HDD, Windows 8.1 64-bit.
> On this machine, **offline batch separation works**; **real-time separation does not**.

---

## Features

### Working

- **Stage 1 — Offline instrument recognition**
  - Record labelled samples from an audio interface, or import existing files
  - Extract PANNs CNN14 embeddings (2048-dim) as features
  - Train a lightweight logistic-regression classifier on the embeddings
  - Predict instrument from live input with a confidence score
  - Human confirmation prompt when confidence < 60%
  - Dataset organized by folder: `data/samples/<label>/*.wav`

- **Stage 2 — Offline source separation**
  - 4-stem separation via Open-Unmix (`umxhq`): vocals, drums, bass, other
  - File input: `python -m stemlab.cli separate input.wav --output-dir stems`
  - Live capture path: record a chunk from the mixer, then separate it
  - Rolling "capture → separate" loop in the GUI

- **GUI (PyQt5)**
  - Record / Train / Predict / Separate tabs
  - Groups table showing stem path, size, Play button, and per-stem recognition
  - Device selection for capture and prediction

### Not working yet (honest limits)

- **No real-time continuous separation.** The "live" loop captures a chunk,
  stops, separates, then captures the next chunk. Audio during separation is
  lost. Updates are intermittent, not continuous.
- **No individual-instrument separation.** Off-the-shelf models produce 4
  groups only. Piano, keyboard, acoustic guitar and electric guitar all land
  in `other`. Separating those individually requires custom fine-tuning.
- **No Sidecar integration / multichannel output routing.**
- **Classifier dataset incomplete.** Only piano + drums have been tested.
  Keyboard, bass, acoustic guitar, electric guitar and vocals are recorded
  but not yet trained.
- **Real-time separation is not feasible on the development hardware** (see
  [Hardware requirements](#hardware-requirements)). Offline batch separation is.

---

## Architecture
stemlab/
├── config.py # paths, sample rate, labels, CLIP_DURATION
├── audio_io.py # device listing, recording, file import
├── dataset.py # load samples, label indexing
├── features.py # PANNs CNN14 embedding extraction
├── train.py # train logistic-regression classifier
├── predict.py # inference + confidence + human confirmation
├── separate.py # Open-Unmix 4-stem separation + live loop
├── cli.py # command-line entry point
└── gui.py # PyQt5 interface


---

## Installation

Requires **Python 3.8** (Windows 8.1 compatible).

```bash
cd C:\Users\Kids\Desktop\Projects\Stem-lab
python -m venv venv
venv\Scripts\activate

pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install sounddevice librosa scikit-learn joblib numpy
pip install panns-inference openunmix PyQt5


Model weights (one-time download, then fully offline)
PANNs CNN14 — download Cnn14_mAP=0.431.pth (~327 MB) from
https://zenodo.org/record/3987831 and place in
pretrained/Cnn14_mAP=0.431.pth

PANNs labels CSV — download class_labels_indices.csv from
http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv
and place in %USERPROFILE%\panns_data\class_labels_indices.csv

Open-Unmix umxhq — download the 4 .pth files from
https://zenodo.org/records/3370489 and place in
%USERPROFILE%\.cache\torch\hub\checkpoints\:

text
vocals-b62c91ce.pth
drums-9619578f.pth
bass-8d85a5bd.pth
other-b52fbbf7.pth
After these files are in place, no network connection is required.

Usage
CLI
bash
# list audio input devices
python -m stemlab.cli devices

# record samples (5 s each, 10 clips, from device 7)
python -m stemlab.cli record piano --count 10 --device 7

# train the classifier
python -m stemlab.cli train

# predict from live input
python -m stemlab.cli predict --device 7

# separate a file into 4 stems
python -m stemlab.cli separate input.wav --output-dir stems
GUI
bash
python -m stemlab.gui
Tabs: Record, Train, Predict, Separate.

Hardware requirements
Test & development machine
Component	Spec
Model	Dell Latitude 3330
CPU	Intel Core i3-3217U @ 1.80 GHz (2 cores / 4 threads)
RAM	4 GB
GPU	Intel HD Graphics 4000 (no CUDA)
Storage	HDD
OS	Windows 8.1, 64-bit
This is the machine the project was built and tested on. On it, offline batch
separation works, but real-time separation does not — the CPU is slower
than real-time for Open-Unmix.

Minimum (batch separation)
Component	Requirement	Notes
CPU	Any modern x86-64	Open-Unmix runs on CPU
RAM	4 GB absolute, 8 GB recommended	4 GB works but swaps heavily
GPU	Not required	CPU-only is viable for batch
Storage	Several GB for model weights	Open-Unmix ~140 MB
Recommended (near-real-time)
Component	Requirement	Notes
GPU	NVIDIA GTX 1060 6 GB or better, RTX series recommended	Real-time separation is a GPU task
RAM	16 GB	Load models and buffers without swapping
CPU	Modern multi-core (8th-gen i7 or equivalent)	Audio buffering and data transfer
Storage	SSD	Faster model loading and stem writing
Best (maximum quality for this project)
Component	Requirement	Notes
GPU	NVIDIA RTX 3060 / 4060 or better, 8 GB+ VRAM	Handles htdemucs_6s and ensembles
RAM	32 GB	Multiple models, long audio, GUI
CPU	Modern 8+ core	Parallel capture, separation, UI
Storage	NVMe SSD, 50 GB+ free	Weights, datasets, stem outputs
Roadmap for contributors
These are the concrete improvements that would move the project toward its
original goal — live, offline, individual-instrument separation and routing.

1. Separation quality & CPU viability
Switch to HTDemucs v4 (htdemucs_6s). It adds guitar and piano
as separate stems, directly improving individual-instrument coverage over
Open-Unmix's fixed 4 stems. CPU-viable at ~1.5× track duration; MIT license
for code and weights.

Keep Open-Unmix as a lightweight fallback for low-RAM machines.

2. Real-time / low-latency path
Implement streamed offline-model inference. Recent work shows unmodified
offline models can run in a streaming context with one-hop latency (~23 ms).
At equal algorithmic latency, streamed HT-Demucs matches dedicated
real-time models — and only HT-Demucs runs faster than real-time on GPU.

Build a ring-buffer + overlapping-window pipeline instead of the current
capture-then-process loop.

Reference: python-audio-separator-live (GPU ~1.7 s latency; CPU ~10× slower).

3. Instrument recognition on the other stem
Use the Stage 1 classifier (or an AST-based tagger such as MIT's Audio
Spectrogram Transformer) to identify what is inside other.wav.

Cache tags alongside the stems, as in the Bandlizer approach.

This is the practical bridge between separation and the 7-class recognition
goal.

4. Training data for individual instruments
Extending separation beyond 4 stems is a data distribution and labeling
problem, not just an architecture problem. Sparse / low-energy / overlapping
instruments degrade performance even when the model supports more classes.

Practical path:

Class-balanced aligned datasets (exclude dominant classes like vocals
from overwhelming training)

Musically-motivated augmentation for sparse instruments (harmonic
adaptation, unison mixing)

Fine-tune per-instrument specialists on top of a shared encoder

5. GPU acceleration
Add CUDA / MPS support for separation. GPU is 20–50× faster than CPU.

demucs-infer auto-detects CUDA / MPS and falls back to CPU on OOM —
a good reference implementation.

6. Multichannel output routing (Stage 5)
Route separated stems to individual channels / Sidecar strips.

Implement gain, EQ, compression per stem.

Prepare for remote control over a local Wi-Fi network.

7. Packaging
PyInstaller spec that bundles openunmix, panns_inference weights and
the Qt runtime into a standalone Windows EXE.

Contributing
Fork the repo and create a branch: git checkout -b feature/your-feature

Keep changes modular — new separators go in separate.py, new recognizers
in features.py / predict.py, GUI additions in gui.py.

Update this README if you change features, requirements or limits.

Do not overclaim. If a feature is batch-only, say so. If a stem still
collapses instruments into other, document it.

Open a pull request with a short description of what changed and why.

Good first issues: (label these on GitHub after publishing)

Add htdemucs_6s as an alternative backend in separate.py

Implement stem cleanup (keep only latest N cycles on disk)

Add a GPU-device selector to the GUI

Write a pytest suite for dataset.py and features.py

Add a screenshot to docs/screenshot.png and reference it here

License
MIT — see LICENSE.

Acknowledgements
PANNs — CNN14 pretrained audio tagging

Open-Unmix — source separation

Demucs — recommended future separator

python-audio-separator-live — reference for streaming separation