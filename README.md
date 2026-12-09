<div align="center">

# 🎯 Multimodal CTR Prediction — Codabench Competition #5372

### A target-aware Transformer + Cross-network CTR model on MicroLens-1M x2

[![Competition](https://img.shields.io/badge/Codabench-Competition%20%235372-1565C0)](https://www.codabench.org/competitions/5372/)
[![Dataset](https://img.shields.io/badge/Dataset-MicroLens--1M%20x2-7B1FA2)](#-dataset)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Val AUC](https://img.shields.io/badge/Validation%20AUC-0.7764-2E7D32)](#-results)
[![Notebooks](https://img.shields.io/badge/Notebooks-4-F37626?logo=jupyter&logoColor=white)](#-notebooks)

### 🎥 [**Watch the 1-minute architecture walkthrough**](PUT_YOUR_VIDEO_LINK_HERE)

</div>

---

## ✨ TL;DR

Given a user's click history and a candidate video, predict the **probability that the user clicks it** (CTR).

We split the work into two sub-tasks, benchmark them in controlled experiments, then check whether combining them helps:

| | Sub-task | What we vary | What stays fixed |
|---|---|---|---|
| **Task 1** | Multimodal **item embeddings** | PCA / semantic + collaborative / autoencoder tables | Official DIN model |
| **Task 2** | **CTR architecture** | Pooling, cross-network, Transformer, short-term interest | Official embedding table |
| **Cascade** | Both | Best CTR model retrained on the Task 1 table | — |

**Final submission:** Task 2 model — 1-layer Transformer + target-aware attention + cross network, reaching **0.7764 validation AUC**.
Every choice is made on **validation AUC only**; the test set is never used for selection.

---

## 🏗️ Architecture

### 1. End-to-end pipeline

```mermaid
flowchart TB
    DATA[("📦 MicroLens-1M x2<br/>6.2M train · 340K valid · 343K test<br/>91,718 items · tags · 128-d embeddings<br/>raw text + image vectors")]

    subgraph N1["① 01 · Official baseline"]
        B1["Official DIN<br/>official embedding table"]
    end

    subgraph N2["② 02 · Task 1 — Item embeddings"]
        E0["Raw text BERT 768-d<br/>+ image CLIP 1024-d"]
        E1["PCA concat"]
        E2["PCA independent"]
        E3["Semantic + collaborative<br/>PCA + SVD of user-item matrix"]
        E4["AE · DAE · Contrastive"]
        E6["Table used downstream:<br/>L2-normalised official 128-d"]
        E0 --> E1
        E0 --> E2
        E0 --> E3
        E0 --> E4
        E1 -.-> E6
        E2 -.-> E6
        E3 -.-> E6
        E4 -.-> E6
    end

    subgraph N3["③ 03 · Task 2 — CTR architecture"]
        C0["Official table, frozen"]
        C1["TargetAware-Cross<br/>6 controlled variants"]
        C2["Winner: Transformer + Cross<br/>AUC 0.7764"]
        C0 --> C1
        C1 --> C2
    end

    subgraph N4["④ 04 · Cascade + final choice"]
        S1["Retrain winner on Task 1 table<br/>AUC 0.7757"]
        S2["Pick best by validation AUC"]
        S3["best_submission.zip<br/>= Task 2 model"]
        S1 --> S2
        S2 --> S3
    end

    OUT(["🏆 Codabench<br/>prediction.csv"])

    DATA --> N1
    DATA --> N2
    DATA --> N3
    N2 -- "table" --> N4
    N3 -- "best config + weights" --> N4
    N4 --> OUT

    classDef data fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef base fill:#ECEFF1,stroke:#455A64,color:#263238
    classDef emb fill:#FFF3E0,stroke:#EF6C00,color:#E65100
    classDef model fill:#F3E5F5,stroke:#7B1FA2,color:#4A148C
    classDef final fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    class DATA data
    class B1 base
    class E0,E1,E2,E3,E4,E6 emb
    class C0,C1,C2 model
    class S1,S2,S3,OUT final
```

### 2. The CTR model — `TargetAware-Cross` (final configuration)

```mermaid
flowchart LR
    subgraph IN["Inputs per item"]
        I1["Item ID<br/>embedding 64-d"]
        I2["5 tags<br/>mean embedding 64-d"]
        I3["Multimodal vector<br/>128-d, frozen table"]
    end

    FUSE["Concat → Linear → LayerNorm → GELU<br/>item representation 64-d"]
    I1 --> FUSE
    I2 --> FUSE
    I3 --> FUSE

    FUSE --> H["History: last 50 items<br/>padding mask"]
    FUSE --> T["Target item"]

    H --> TR["Transformer encoder<br/>1 layer · 4 heads"]
    TR --> ATT["Target-aware attention<br/>softmax of q·k"]
    T --> ATT
    ATT --> LONG["Long-term interest"]
    TR --> SHORT["Short-term interest<br/>mean of last 8 items"]

    LV["Likes + views<br/>level embeddings"] --> CAT
    T --> CAT["Concat 6 fields · 384-d<br/>target · long · target×long<br/>likes · views · short"]
    LONG --> CAT
    SHORT --> CAT

    CAT --> CROSS["Cross network<br/>2 low-rank layers"]
    CAT --> MLP["MLP<br/>384 → 256 → 128"]
    CROSS --> OUTL["Concat → Linear"]
    MLP --> OUTL
    OUTL --> P(["σ → click probability"])

    classDef in fill:#E3F2FD,stroke:#1565C0,color:#0D47A1
    classDef core fill:#F3E5F5,stroke:#7B1FA2,color:#4A148C
    classDef out fill:#E8F5E9,stroke:#2E7D32,color:#1B5E20
    class I1,I2,I3,LV in
    class FUSE,H,T,TR,ATT,LONG,SHORT,CAT,CROSS,MLP core
    class OUTL,P out
```

---

## 📈 Results

Validation AUC (seed `20242025`, Tesla T4, early stopping with patience 3):

| Model | Validation AUC | LogLoss |
|---|---|---|
| **Task 2 — Transformer + Cross (official table)** ⭐ *submitted* | **0.7764** | 0.4190 |
| Cascade — same architecture, L2-normalised official table | 0.7757 | 0.4181 |

> ⚠️ MicroLens **x2** replaces x1, whose labels were found to leak information and inflate AUCs. Our validation scores are **not comparable** with 2025 leaderboard values.

### 🧪 Task 2 — architecture ablations (official embedding table)

| Experiment | What changes | AUC | LogLoss |
|---|---|---|---|
| **`transformer_cross`** ⭐ | + 1 Transformer encoder layer on the history | **0.7764** | 0.4190 |
| `attn_cross` | Attention pooling + cross network + short-term interest | 0.7688 | 0.4236 |
| `sparse_cross` | ReLU-sparse attention weights | 0.7685 | 0.4237 |
| `attn_mlp` | No cross network | 0.7663 | 0.4252 |
| `mean_cross` | Mean pooling instead of attention | 0.7662 | 0.4239 |
| `no_short` | No short-term interest | 0.7656 | 0.4263 |

**What we learned**
- 🔁 **Sequence modelling matters most**: adding one Transformer layer gives **+0.0076 AUC** over attention pooling alone.
- 🎯 **Target-aware attention** beats mean pooling (+0.0025), the **cross network** helps (+0.0025) and the **short-term interest** (last 8 items) helps (+0.0031).
- 📉 **Fast overfitting**: validation AUC peaks at epoch 2–3 while training loss keeps falling, so early stopping is essential.
- 🧮 **L2-normalising the official embeddings did not help** (0.7757 vs 0.7764), so the Task 2 model is the one submitted.

---

## 📓 Notebooks

Run them **in order** — each one writes artifacts consumed by the next.

| # | Notebook | Goal | Main output |
|---|---|---|---|
| 1 | [`01_Baseline_Officielle.ipynb`](01_Baseline_Officielle.ipynb) | Official DIN baseline with our memory-mapped loader (asserted identical to the official collator) | `baseline.zip` |
| 2 | [`02_Task1_Multimodal_Embedding.ipynb`](02_Task1_Multimodal_Embedding.ipynb) | Embedding candidates built from raw BERT + CLIP vectors, plus the table passed to the cascade | `best_item_info.parquet` |
| 3 | [`03_Task2_CTR_Prediction.ipynb`](03_Task2_CTR_Prediction.ipynb) | Six controlled CTR architectures on the official table | `best_task2.pt`, `task2.zip` |
| 4 | [`04_Cascade_Soumission.ipynb`](04_Cascade_Soumission.ipynb) | Retrain the winner on the Task 1 table, compare, export the best | `best_submission.zip` |

### Task 1 — embedding candidates implemented in notebook 02

| Method | Idea |
|---|---|
| `pca_concat` | PCA on concatenated text + image vectors |
| `pca_independent` | PCA per modality (64 + 64), L2-normalised, then concatenated |
| `semantic_collab` | Text/image PCA **+** SVD of the binary user-item matrix (train positives only) |
| `ae` / `dae` / `contrastive` | Gated fusion autoencoder, denoising variant, text-image contrastive loss |

---

## 📦 Dataset

**MicroLens-1M x2** (downloaded automatically from ModelScope, `reczoo/MicroLens_1M_x2`):

| Split | Rows | Notes |
|---|---|---|
| Train | 6,155,540 | CTR = 20 % |
| Valid | 340,220 | CTR = 20 % |
| Test | 343,025 | unlabeled |

91,718 items · up to 50 history items per sample (median 8) · 5 tags per item · official 128-d multimodal embedding · raw BERT (768-d) and CLIP-RN50 (1024-d) features.
Submission: `prediction.csv` with columns `ID` and `Task1&2`.

---

## 🔒 Reproducibility & no-leakage guarantees

- ✅ **Single seed** (`20242025`); deterministic cuDNN.
- ✅ **SHA-256 fingerprints** of every data file, re-checked between notebooks.
- ✅ **Loader parity test**: our batches are asserted equal to the official `BatchCollator`.
- ✅ **No label leakage**: PCA/autoencoders never see labels; collaborative SVD uses **train positives only**.
- ✅ **No test-set selection**: models are chosen on validation AUC.
- ✅ **Submission validator**: shape, range `[0, 1]`, IDs and zip content are checked before saving.

---

## 🚀 Quick start

```bash
git clone https://github.com/USERNAME/REPO_NAME.git
cd REPO_NAME
pip install modelscope pyarrow pyyaml fuxictr==2.3.10 "ray[data]>=2.52.0" polars
```

Designed for **Kaggle (GPU)**.

1. Run `01` → `02` → `03` (each creates its `mmctr_0X/` folder).
2. Run `04`; if the notebooks ran in separate sessions, set `TASK1_DIR`, `TASK2_DIR`, `BASELINE_DIR`.
3. Upload `mmctr_04/best_submission.zip` to Codabench.

## 📚 Documentation

| File | Content |
|---|---|
| [`docs/PLAN_EXPERIMENTAL.md`](docs/PLAN_EXPERIMENTAL.md) | Experimental protocol, decision rules, planned ablations |
| [`docs/ETAT_DE_L_ART.md`](docs/ETAT_DE_L_ART.md) | Competition rules, data contract, review of 2025 winning approaches |
| [`docs/KAGGLE_SETUP.md`](docs/KAGGLE_SETUP.md) | Detailed Kaggle setup, memory and stability notes |
| [`tests/test_synthetique.py`](tests/test_synthetique.py) | CPU smoke tests on synthetic data (no real benchmark) |

## 📁 Repository structure

```
├── 01_Baseline_Officielle.ipynb
├── 02_Task1_Multimodal_Embedding.ipynb
├── 03_Task2_CTR_Prediction.ipynb
├── 04_Cascade_Soumission.ipynb
├── docs/
│   ├── PLAN_EXPERIMENTAL.md
│   ├── ETAT_DE_L_ART.md
│   └── KAGGLE_SETUP.md
├── tests/
│   ├── test_synthetique.py
│   └── QA_synthetique.log
└── README.md
```

## 🙏 Acknowledgements

Built on the official [WWW 2025 MMCTR challenge repository](https://github.com/reczoo/WWW2025_MMCTR_Challenge) and [FuxiCTR](https://github.com/reczoo/FuxiCTR).

## 👩‍💻 Author

**Amal Boujoudar (Melo)** — Master WISD, Faculté des Sciences Dhar El Mahraz, Fès

⭐ If this helped you, consider starring the repo!
