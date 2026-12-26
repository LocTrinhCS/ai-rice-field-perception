# Dataset Setup Guide

Datasets are not committed to Git (`data/` is ignored in `.gitignore`). Follow the layout below once data is downloaded locally.

## 1. Datasets

| Dataset | Domain | Official Source | Local Folder |
|---|---|---|---|
| **Rice Leaf Disease Image Samples** (Sethy et al., 2020) | Source (close-up crops, 5,932 images) | [Mendeley Data](https://data.mendeley.com/datasets/fwcj7stb8r) | `data/raw/sethy/` |
| **Paddy Doctor** (Petchiammal et al., 2023) | Target (field photos, 16,225 images) | [IEEE DataPort](https://ieee-dataport.org/node/10108) | `data/raw/paddy_doctor/` |

## 2. Expected Directory Layout

Each raw dataset directory should contain one folder per class:

```text
data/raw/
├── sethy/
│   ├── Bacterialblight/
│   ├── Blast/
│   ├── Brownspot/
│   └── Tungro/
└── paddy_doctor/
    ├── bacterial_leaf_blight/
    ├── blast/
    ├── brown_spot/
    ├── tungro/
    └── ... (additional Paddy Doctor classes for reproduction benchmark)
```

## 3. Canonical 4-Class Mapping

For cross-domain experiments (`--shared-only`), raw folder names are mapped automatically via `src/rice_perception/data/classes.py`:

| ID | Canonical Class | Accepted Source / Target Variants |
|---|---|---|
| `0` | `bacterial_leaf_blight` | `Bacterialblight`, `bacterial_blight`, `bacterial_leaf_blight`, `blb` |
| `1` | `blast` | `Blast`, `blast`, `leaf_blast`, `rice_blast` |
| `2` | `brown_spot` | `Brownspot`, `brown_spot`, `leaf_brown_spot` |
| `3` | `tungro` | `Tungro`, `tungro`, `rice_tungro` |

## 4. Generating Leakage-Safe Splits

Run near-duplicate grouping and stratified group splits:

```bash
make splits-sethy
make splits-paddy
```

This writes `train.csv`, `val.csv`, `test.csv`, and `split_summary.json` under `data/splits/`.
