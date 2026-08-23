import sitecustomize  # noqa: F401

import json
from pathlib import Path

from models.model_loader import load_class_names, load_disease_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_disease_model_loads_and_matches_class_count():
	model = load_disease_model()
	assert model is not None

	class_names = load_class_names(int(model.output_shape[-1]))

	assert len(class_names) == model.output_shape[-1]