# AI Rice Field Perception

[![CI](https://github.com/LocTrinhCS/ai-rice-field-perception/actions/workflows/ci.yml/badge.svg)](https://github.com/LocTrinhCS/ai-rice-field-perception/actions/workflows/ci.yml)
[![Pages](https://img.shields.io/badge/GitHub%20Pages-Live-166534)](https://loctrinhcs.github.io/ai-rice-field-perception/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Research project for **Computer Vision & Perceptive AI** at the **Vietnamese-German University (VGU)** (December 2026 – March 2027, Lecturer: Thanh-Sach Le).

**Core Question:** With matched parameter counts and one shared training protocol, do Vision Transformers lose less macro-F1 than CNNs when moving from cropped close-ups to real field photos of rice?

**Status:** Milestone G1 (research proposal, awaiting lecturer approval). No experiments have been run yet.

## Links

- **Live Project Page:** https://loctrinhcs.github.io/ai-rice-field-perception/
- **Proposal (Markdown):** [docs/index.md](docs/index.md)
- **Dataset Setup Guide:** [docs/datasets.md](docs/datasets.md)

## Team

1. **Trịnh Đức Lộc**
2. **Trần Đăng Tư**
3. **Nguyễn Tiến Khoa**
4. **Võ Tự Đức**

## Repository Structure

- `docs/` — G1 proposal, dataset setup guide, and GitHub Pages site
- `configs/` — Planned experiment YAML configurations
- `src/rice_perception/` — Data, model, training, and evaluation modules
- `scripts/` — CLI scripts for splits, training, evaluation, and robustness probes
- `tests/` — Unit tests (verified automatically via GitHub Actions CI)

## Local Setup & Tests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

make test
```

*(Datasets, training runs, and model checkpoints are kept local and excluded via `.gitignore`.)*
