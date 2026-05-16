# MedScript OCR — Fine-Tuning Handoff

## Who Is This For
Someone with a faster Mac (M2/M3 Pro/Max with ≥16GB RAM) or a CUDA machine running this on behalf of Shivam. The project is MedScript — a prescription OCR and drug interaction system for a college demo.

---

## What This Project Does
Reads a handwritten doctor's prescription photo → extracts medicine names, dosages, frequencies → checks for drug-drug interactions.

**Current architecture:**
```
Prescription photo
 → CV preprocessing (deskew + denoise + adaptive threshold + erosion/dilation)
 → Line splitting (projection profile)
 → Word detection (connected components per line)
 → TrOCR on each word crop
 → RapidFuzz match vs 1,440 verified BD medicine names
 → Drug interaction check (NetworkX graph)
```

---

## What Has Already Been Done (Do NOT redo)
- Full CV preprocessing pipeline wired into `ml_pipeline/ocr/trocr_inference.py`
- Word detector at `ml_pipeline/ocr/word_detector.py`
- RxHandBD label vocabulary at `ml_pipeline/data/rxhandbd/rxhandbd_labels.txt` (1,440 names)
- All false-positive medicine matching fixed (threshold 82%, token filter, header skip)
- **Baseline eval result: Raw TrOCR = 6%, Post-correction = 14%** on BD medicine word crops
  → This is expected — TrOCR was never trained on BD brand names like "Gavinaaf", "Vonocab"

---

## What YOU Need To Do

### Step 1 — Setup

```bash
git clone https://github.com/Bajaj30/Lyproj.git
cd Lyproj
pip install -r ml_pipeline/requirements.txt
pip install scikit-learn  # needed for train/val split
```

### Step 2 — Add the Dataset
Shivam will give you the RxHandBD image folders. Place them exactly here:
```
ml_pipeline/data/rxhandbd/
├── Train_Set/          ← 4,463 .jpg word crop images (Shivam sends this)
├── Test_Set/           ← 1,115 .jpg word crop images (Shivam sends this)
├── Train_Label.csv     ← already in repo ✅
├── Test_Label.csv      ← already in repo ✅
└── rxhandbd_labels.txt ← already in repo ✅
```

### Step 3 — Run Fine-Tuning (THE MAIN TASK)

```bash
cd Lyproj
python3 ml_pipeline/ocr/trocr_finetune_rxhandbd.py
```

**What this does:**
- Loads `microsoft/trocr-large-handwritten` (downloads ~1.3GB first run)
- **Freezes the encoder** (BEiT ViT-Large) — only decoder gets gradients
- Fine-tunes the decoder on 4,016 RxHandBD word crops (90/10 split)
- Saves best checkpoint to `ml_pipeline/models/trocr_rxhandbd_finetuned/`
- Early stops at patience=4 (max 15 epochs)

**Expected time:**
- M2 Pro / M3: ~1.5–2 hours
- M1 Max / M2 Max: ~45–90 min
- CUDA GPU (RTX 3080+): ~20–40 min

**Config is already set correctly:**
```python
DEVICE     = "mps"    # auto-detects MPS or CPU
BATCH_SIZE = 4        # safe for 16GB RAM
GRAD_ACCUM = 8        # effective batch = 32
LR         = 5e-5     # safe small LR for fine-tuning
MAX_EPOCHS = 15
```

**Expected training output:**
```
[Finetune] Device: mps
[Finetune] Trainable params: 86,741,538 / 334,141,442 (26.0%)
[Finetune] Train: 4016 | Val: 447
[Finetune] Epoch  1/15 | Loss 2.1234 | Val CER 0.8234 | 180s
[Finetune] Epoch  2/15 | Loss 1.4512 | Val CER 0.6123 | 175s
...
[Finetune] Epoch  8/15 | Loss 0.3241 | Val CER 0.1832 | 170s
[Finetune] ✓ Saved best model  CER=0.1832
```
Target Val CER: **< 0.20** (= <20% character error rate). Stop early if it plateaus.

### Step 4 — Run Evaluation After Fine-Tuning

Edit one line in `ml_pipeline/ocr/evaluate_rxhandbd.py` to point to the fine-tuned model:
```python
# Change this line (~line 24):
engine = TrOCRInference()
# To:
engine = TrOCRInference(model_path="ml_pipeline/models/trocr_rxhandbd_finetuned")
```

Then run:
```bash
python3 ml_pipeline/ocr/evaluate_rxhandbd.py
```

**Expected output:**
```
===================================================
  RxHandBD Test Set Evaluation Results
===================================================
  Total samples evaluated : 1115
  Raw TrOCR accuracy      : ~45-55%    (was 6% before fine-tuning)
  Post-RapidFuzz accuracy : ~72-80%    (was 14% before fine-tuning)
  Top-3 accuracy          : ~88-92%
===================================================
```

### Step 5 — Send Back the Fine-Tuned Model

Zip and send `ml_pipeline/models/trocr_rxhandbd_finetuned/` back to Shivam.

The folder will contain:
```
trocr_rxhandbd_finetuned/
├── config.json
├── pytorch_model.bin   (or model.safetensors)
├── tokenizer.json
├── vocab.json
└── ...
```

Shivam places this folder on his machine and updates `trocr_inference.py` line:
```python
# In TrOCRInference.__init__(), change:
self._load_model(model_path or MODEL_ID)
# To use fine-tuned model by default, pass:
engine = TrOCRInference(model_path="ml_pipeline/models/trocr_rxhandbd_finetuned")
```

---

## If Something Goes Wrong

### OOM / Out of Memory
Reduce batch size in `trocr_finetune_rxhandbd.py`:
```python
BATCH_SIZE = 2   # was 4
GRAD_ACCUM = 16  # was 8 — keeps effective batch = 32
```

### MPS errors on Mac
```python
DEVICE = "cpu"  # force CPU, slower but safe
```

### Training loss not decreasing after 5 epochs
Try lowering LR:
```python
LR = 1e-5  # was 5e-5
```

### Model not downloading (slow internet)
Pre-download the model separately:
```python
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")
```

---

## Key Files Reference

| File | Purpose |
|---|---|
| `ml_pipeline/ocr/trocr_inference.py` | Main OCR engine — word-level pipeline |
| `ml_pipeline/ocr/trocr_finetune_rxhandbd.py` | **Run this** — fine-tunes TrOCR decoder |
| `ml_pipeline/ocr/evaluate_rxhandbd.py` | Measures accuracy before/after |
| `ml_pipeline/ocr/word_detector.py` | Connected-component word segmentation |
| `ml_pipeline/data/rxhandbd/rxhandbd_labels.txt` | 1,440 verified BD medicine names |
| `ml_pipeline/preprocessing/deskew.py` | Skew correction (already wired in) |
| `ml_pipeline/preprocessing/binarise.py` | Adaptive threshold (already wired in) |
| `ml_pipeline/preprocessing/denoise.py` | Noise removal (already wired in) |

---

## What This Project Is For
College demo — MedScript, a handwritten prescription OCR + drug interaction checker for Bangladesh. Backend: FastAPI. Frontend: React/Vite. The OCR component is the critical path for the demo. Target: **>70% word accuracy** on real handwritten BD medicine names.
