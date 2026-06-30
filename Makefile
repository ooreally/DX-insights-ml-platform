PYTHON ?= python3

.PHONY: all data features train dashboard verify

all: data features train dashboard verify

data:
	$(PYTHON) src/dx_insights/data_generation/generate_telemetry.py

features:
	$(PYTHON) src/dx_insights/pipelines/build_features.py

train:
	$(PYTHON) src/dx_insights/models/train_models.py

dashboard:
	$(PYTHON) src/dx_insights/reporting/build_dashboard.py

verify:
	$(PYTHON) src/dx_insights/validation/verify_project.py
