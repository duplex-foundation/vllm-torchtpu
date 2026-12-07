# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for Qwen4Exp W4A8 INT4 routing_moe plan & quant-method wiring."""

from __future__ import annotations

import dataclasses
from unittest.mock import patch

import jax.numpy as jnp
import pytest

from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16 import (  # noqa: E501
    VllmCompressedTensorsW4A16MoEMethod,
)
from vllm_torchtpu.models.qwen4_exp.adapter import moe as moe_adapter
from vllm_torchtpu.models.qwen4_exp.layers.moe import (
    _resolve_scale_ndim,
    _RoutingMoEQuantMethod,
)


@dataclasses.dataclass(frozen=True)
class _FakeRoutingGmmPlanWithBitcast:
    acc_dtype: jnp.dtype | None = None
    target_bitcast_weight_dtype: jnp.dtype | None = None


@dataclasses.dataclass(frozen=True)
class _FakeRoutingGmmPlanLegacy:
    acc_dtype: jnp.dtype | None = None


class _FakeW4A8QuantMethod:
    def __init__(self) -> None:
        self.carrier_enabled = False

    def enable_routing_moe_int4_carrier(self) -> None:
        self.carrier_enabled = True

    @property
    def routing_moe_target_bitcast_weight_dtype(self) -> str | None:
        return "int4" if self.carrier_enabled else None

    @property
    def routing_moe_acc_dtype(self) -> str | None:
        return "float32"


def test_quant_method_protocol_and_scale_ndim() -> None:
    """W4A8 quant methods satisfy _RoutingMoEQuantMethod and resolve 4D scales."""
    fake = _FakeW4A8QuantMethod()
    assert isinstance(fake, _RoutingMoEQuantMethod)
    assert _resolve_scale_ndim(fake) == 4
    assert fake.routing_moe_target_bitcast_weight_dtype is None
    fake.enable_routing_moe_int4_carrier()
    assert fake.routing_moe_target_bitcast_weight_dtype == "int4"
    assert fake.routing_moe_acc_dtype == "float32"

    # Ensure VllmCompressedTensorsW4A16MoEMethod implements the protocol methods.
    for attr in (
        "enable_routing_moe_int4_carrier",
        "routing_moe_target_bitcast_weight_dtype",
        "routing_moe_acc_dtype",
    ):
        assert hasattr(VllmCompressedTensorsW4A16MoEMethod, attr)


def test_resolve_gmm_plan_uses_target_bitcast_weight_dtype() -> None:
    """Uses in-kernel RoutingGmmPlan.target_bitcast_weight_dtype when supported."""
    with patch.object(
        moe_adapter.gmm_plan_lib,
        "RoutingGmmPlan",
        _FakeRoutingGmmPlanWithBitcast,
    ):
        gmm_plan, fallback = moe_adapter._resolve_gmm_plan(
            target_bitcast_weight_dtype="int4",
            acc_dtype="float32",
            is_4bit=True,
        )
    assert fallback is None
    assert gmm_plan == _FakeRoutingGmmPlanWithBitcast(
        acc_dtype=jnp.dtype(jnp.float32),
        target_bitcast_weight_dtype=jnp.dtype(jnp.int4),
    )


def test_resolve_gmm_plan_falls_back_when_tokamax_lacks_bitcast() -> None:
    """Falls back to external XLA bitcast on older Tokamax builds."""
    with patch.object(
        moe_adapter.gmm_plan_lib,
        "RoutingGmmPlan",
        _FakeRoutingGmmPlanLegacy,
    ):
        gmm_plan, fallback = moe_adapter._resolve_gmm_plan(
            target_bitcast_weight_dtype="int4",
            acc_dtype=None,
            is_4bit=True,
        )
    assert fallback == jnp.dtype(jnp.int4)
    assert gmm_plan == _FakeRoutingGmmPlanLegacy(acc_dtype=jnp.dtype(jnp.float32))


def test_resolve_gmm_plan_fp8_leaves_defaults_unchanged() -> None:
    """FP8 path (is_4bit=False, no overrides) returns None to keep Tokamax defaults."""
    gmm_plan, fallback = moe_adapter._resolve_gmm_plan(
        target_bitcast_weight_dtype=None,
        acc_dtype=None,
        is_4bit=False,
    )
    assert gmm_plan is None
    assert fallback is None


def test_validate_w4a8_args_rejects_unknown_dtypes() -> None:
    """Rejects unsupported target_bitcast_weight_dtype or acc_dtype strings."""
    with pytest.raises(ValueError, match="target_bitcast_weight_dtype"):
        moe_adapter._validate_w4a8_args(
            target_bitcast_weight_dtype="fp8", acc_dtype=None
        )
    with pytest.raises(ValueError, match="acc_dtype"):
        moe_adapter._validate_w4a8_args(
            target_bitcast_weight_dtype=None, acc_dtype="int32"
        )
