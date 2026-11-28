"""TeaCache must not reuse an output computed under a different scheduled LoRA scale.

TeaCache decides reuse from the sigma change alone; ASDX_LoraSchedule changes the
model weights between steps, so a cached output from the previous strength is stale.
Drives the real `_run_zimage` loop with a fake transformer and the real
`_update_lora_schedule` (only the weight re-apply is stubbed)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.support.comfy_stub import install_comfy_stubs, load_node_module

install_comfy_stubs()
core_mod = load_node_module("sampler.core")
lora_mod = load_node_module("lora")


class _FakeZImage:
    def __init__(self):
        self.called_steps: list[float] = []

    def predict(self, noise, context, sigma, img_h, img_w):
        self.called_steps.append(sigma)
        return mx.zeros_like(noise)


def _run(monkeypatch, start, middle, end):
    monkeypatch.setattr(lora_mod.ASDX_LoraLoader, "_apply_lora_to_transformer",
                        staticmethod(lambda transformer, lora, config: transformer))
    monkeypatch.setattr(core_mod.bridge, "conditioning_zimage_to_mlx",
                        lambda positive, precision: mx.zeros((1, 4, 8)))
    monkeypatch.setattr(core_mod.bridge, "mlx_to_comfy_latent_zimage",
                        lambda noise, h, w, latent: {"samples": noise})
    lora = SimpleNamespace(alpha=None, rank=4)
    lora.scale = lora_mod.base_lora_scale(lora.alpha, lora.rank) * start
    schedule = {"name": "t", "lora": lora, "strength_start": start,
                "strength_middle": middle, "strength_end": end, "strength_curve": "linear"}
    core = core_mod._SamplerCore(
        transformer=_FakeZImage(), config=SimpleNamespace(mlx_dtype=mx.float32),
        positive={}, noise=mx.zeros((1, 4, 64)), height=32, width=32, output_shape=(4, 4),
        model_type="zimage", guidance=1.0, teacache=True, teacache_threshold=0.08,
        kontext=False, kontext_reference_latent=None, kontext_reference_strength=1.0,
        seacache=False, preview=False, lora_schedule=schedule, previewer=None,
        preview_device=None, capability=None, sampler_name="euler", scheduler_name="normal",
        memory_shape=None, mode="auto", image=None, mask=None,
    )
    transformer = core.transformer
    core._run_zimage(steps=20, seed=0)
    return len(transformer.called_steps)


def test_changing_lora_scale_forces_a_real_forward_every_step(monkeypatch):
    assert _run(monkeypatch, start=0.0, middle=10.0, end=0.0) == 20


def test_constant_lora_scale_still_lets_teacache_skip(monkeypatch):
    assert _run(monkeypatch, start=1.0, middle=1.0, end=1.0) < 20
