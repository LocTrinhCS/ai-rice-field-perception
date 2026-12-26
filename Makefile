PYTHON ?= python3

.PHONY: test check splits-sethy splits-paddy

check:
	$(PYTHON) -m compileall -q src scripts tests

test: check
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

splits-sethy:
	$(PYTHON) scripts/prepare_splits.py \
		--dataset sethy \
		--input-dir data/raw/sethy \
		--output-dir data/splits/sethy \
		--shared-only \
		--seed 42

splits-paddy:
	$(PYTHON) scripts/prepare_splits.py \
		--dataset paddy_doctor \
		--input-dir data/raw/paddy_doctor \
		--output-dir data/splits/paddy_doctor_4class \
		--shared-only \
		--seed 42
