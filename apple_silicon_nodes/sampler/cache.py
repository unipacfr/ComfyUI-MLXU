"""Caching mechanisms for the MLX sampler.

Contains:
  - TeaCacheState: pre-forward step skipping via accumulated sigma change
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx


# ── TeaCache State ────────────────────────────────────────────────────

class TeaCacheState:
    """TeaCache state for step skipping.

    The decision is made BEFORE the forward pass, from the accumulated
    relative change of sigma between consecutive steps: when sigma barely
    moved, the transformer output barely moves, so the previous step's
    output is reused and the forward is genuinely skipped. (The previous
    implementation compared full transformer outputs AFTER the forward --
    that could never skip anything, since the expensive work had already
    happened, and it replaced an already-computed exact output with a
    staler one, so it only added cost and degraded quality.)

    Two-phase usage in the sampling loop:
      1. `should_compute(sigma, step, total_steps)` decides skip/recompute.
      2. When recomputing, `record(sigma, output)` stores the fresh output
         and resets the accumulator.
    """

    def __init__(
        self,
        threshold: float = 0.08,
        threshold_end: float | None = None,
        warmup_steps: int = 5,
        final_steps: int = 3,
    ):
        self.threshold = threshold
        self.threshold_end = threshold_end or threshold * 2.0
        self.warmup_steps = warmup_steps
        self.final_steps = final_steps
        self.accumulated: float = 0.0
        self.last_sigma: float | None = None
        self.last_output: mx.array | None = None
        self.last_lora_scale: float | None = None
        self.hits: int = 0
        self.real_steps: int = 0
        self.total_steps: int = 0
        self.metrics: list[dict[str, Any]] = []

    def step_threshold(self, step: int) -> float:
        """Compute adaptive threshold that interpolates between start and end."""
        if self.total_steps <= 0:
            return self.threshold
        active_start = max(1, self.warmup_steps + 1)
        active_end = max(active_start, self.total_steps - self.final_steps)
        if active_end <= active_start:
            return self.threshold
        progress = (step - active_start) / (active_end - active_start)
        progress = max(0.0, min(1.0, progress))
        return self.threshold + (self.threshold_end - self.threshold) * progress

    def should_compute(
        self, sigma: float, step: int, total_steps: int, lora_scale: float | None = None,
    ) -> bool:
        """Return True when this step needs a real forward pass.

        `lora_scale` is the scheduled LoRA scale applied for this step (None
        without a schedule); any change makes the cached output stale.
        """
        self.total_steps = total_steps
        lora_changed = lora_scale != self.last_lora_scale
        self.last_lora_scale = lora_scale

        # Warmup: always compute
        if step <= self.warmup_steps:
            self._record_real(sigma, step, "warmup")
            return True

        # Final steps: always compute for quality
        if total_steps > 0 and step > total_steps - self.final_steps:
            self._record_real(sigma, step, "final_guard")
            return True

        # First step: no previous sigma to compare
        if self.last_sigma is None:
            self._record_real(sigma, step, "first_probe")
            return True

        if lora_changed:
            self._record_real(sigma, step, "lora_scale")
            return True

        rel = abs(sigma - self.last_sigma) / (abs(self.last_sigma) + 1e-6)
        accumulated_next = self.accumulated + rel
        threshold = self.step_threshold(step)

        if accumulated_next <= threshold:
            # Skip: reuse the previous step's output
            self.accumulated = accumulated_next
            self.hits += 1
            self.metrics.append({
                "step": step, "action": "reuse", "rel_sigma": rel,
                "accumulated": accumulated_next, "threshold": threshold,
            })
            return False

        self._record_real(sigma, step, "threshold")
        return True

    def record(self, sigma: float, output: mx.array) -> None:
        """Store the freshly computed output for potential reuse on later steps."""
        self.last_output = output
        self.last_sigma = sigma

    def _record_real(self, sigma: float, step: int, reason: str) -> None:
        """Bookkeeping for a step that will (or must) run a real forward."""
        self.last_sigma = sigma
        self.accumulated = 0.0
        self.real_steps += 1
        self.metrics.append({
            "step": step, "action": "real", "reason": reason,
        })
