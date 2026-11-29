import os
os.environ.setdefault("TRITON_INTERPRET", "1")

import torch

from quantum_infer_vllm.measurement_field import ContextMeasurementField


def test_measurement_field_learns_and_replays_contextual_measurement():
    R, B, K, L = 1, 1, 6, 32
    field = ContextMeasurementField(R, K, torch.device("cpu"), num_buckets=16,
                                    min_conf=0.5, min_obs=1)
    token_ids = (torch.arange(L, dtype=torch.int64) + 100).reshape(1, L)
    total = torch.tensor([10], dtype=torch.int64)
    drafts = torch.full((B, K), 50, dtype=torch.int64)
    conf = torch.full((B, K), 0.1)
    idx = torch.tensor([0], dtype=torch.int64)
    measurements = torch.full((R, K + 1), -1, dtype=torch.int64)

    field.query(token_ids, total, drafts, conf, idx, K)
    assert torch.any(field.keys[0, :K] != 0)
    measurements[0, :K] = 77
    field.ingest(measurements, idx, K)
    field.query(token_ids, total, drafts, conf, idx, K)
    assert torch.all(drafts == 77)
    assert torch.all(conf >= 0.6)
    assert torch.all(conf <= 2.0 / 3.0 + 1e-5)


def test_measurement_field_ignores_unknown_contexts():
    field = ContextMeasurementField(1, 4, torch.device("cpu"), num_buckets=16)
    token_ids = torch.arange(20, dtype=torch.int64).reshape(1, 20)
    total = torch.tensor([8], dtype=torch.int64)
    drafts = torch.full((1, 4), 12, dtype=torch.int64)
    conf = torch.full((1, 4), 0.2)
    idx = torch.tensor([0], dtype=torch.int64)
    before = drafts.clone()
    field.query(token_ids, total, drafts, conf, idx, 4)
    assert torch.equal(drafts, before)
