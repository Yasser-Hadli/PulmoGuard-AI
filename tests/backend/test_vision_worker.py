from uuid import uuid4

import numpy as np

from src.backend import imaging


def test_runs_models_in_order_and_publishes_partial_results(monkeypatch):
    calls = []
    updates = []
    image = np.zeros((8, 8), dtype=np.float32)

    def classify(_):
        calls.append("classification")
        raise RuntimeError("weight unavailable")

    def segment(_, shape, folder, classification):
        calls.append("segmentation")
        assert classification == {"status": "unavailable"}
        return {"mask_state": "mask_empty"}

    def regress(_):
        calls.append("regression")
        return {"surface_pct": 1.5}

    monkeypatch.setattr(imaging, "checked_pixels", lambda _: (image, image.shape))
    monkeypatch.setattr(imaging.engine, "classify", classify)
    monkeypatch.setattr(imaging.engine, "segment", segment)
    monkeypatch.setattr(imaging.engine, "regress", regress)
    monkeypatch.setattr(imaging, "store_output", lambda _, values, status: updates.append((dict(values), status)))
    imaging.run_analysis(uuid4(), {})

    assert calls == list(imaging.STEPS)
    final, state = updates[-1]
    assert state == "partial"
    assert final["classification"]["status"] == "unavailable"
    assert final["segmentation"]["mask_state"] == "mask_empty"
    assert final["regression"]["surface_pct"] == 1.5
