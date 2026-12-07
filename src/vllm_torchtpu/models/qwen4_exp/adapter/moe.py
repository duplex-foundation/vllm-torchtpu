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
"""PyTorch-to-JAX bridge of the Qwen4Exp MoE block to tokamax's routing MoE."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import torch
from tokamax._src.ops.experimental.routing_moe.gmm import plan as gmm_plan_lib
from tokamax._src.ops.experimental.routing_moe.layer import config, modular, plan
from torch.tpu import pallas

from vllm_torchtpu.models.qwen4_exp.adapter.cache_key import hashed_op_name

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.sharding import Mesh


_W4_ITEMSIZE_BITS = 4
_TARGET_BITCAST_DTYPES: dict[str, jnp.dtype] = {
    "int4": jnp.dtype(jnp.int4),
    "uint4": jnp.dtype(jnp.uint4),
}
_ACC_DTYPES: dict[str, jnp.dtype] = {
    "float32": jnp.dtype(jnp.float32),
    "bfloat16": jnp.dtype(jnp.bfloat16),
}


def _validate_w4a8_args(
    *, target_bitcast_weight_dtype: str | None, acc_dtype: str | None
) -> None:
    """Validates optional W4A8 weight-bitcast and accumulator arguments."""
    if (
        target_bitcast_weight_dtype is not None
        and target_bitcast_weight_dtype not in _TARGET_BITCAST_DTYPES
    ):
        raise ValueError(
            f"Unsupported target_bitcast_weight_dtype {target_bitcast_weight_dtype!r}."
        )
    if acc_dtype is not None and acc_dtype not in _ACC_DTYPES:
        raise ValueError(f"Unsupported acc_dtype {acc_dtype!r}.")


def _maybe_bitcast_weight(
    weight: jnp.ndarray, target_dtype: jnp.dtype | None
) -> jnp.ndarray:
    """Bitcasts weight tensor when in-kernel VREG bitcast is unavailable."""
    if target_dtype is None or weight.dtype == target_dtype:
        return weight
    return jax.lax.bitcast_convert_type(weight, target_dtype)


def _supports_target_bitcast_weight_dtype() -> bool:
    """Returns whether installed Tokamax supports RoutingGmmPlan bitcast."""
    return any(
        field.name == "target_bitcast_weight_dtype"
        for field in dataclasses.fields(gmm_plan_lib.RoutingGmmPlan)
    )


def _resolve_gmm_plan(
    *,
    target_bitcast_weight_dtype: str | None,
    acc_dtype: str | None,
    is_4bit: bool,
) -> tuple[gmm_plan_lib.RoutingGmmPlan | None, jnp.dtype | None]:
    """Builds the RoutingGmmPlan and optional XLA bitcast fallback dtype."""
    target_jnp = (
        _TARGET_BITCAST_DTYPES[target_bitcast_weight_dtype]
        if target_bitcast_weight_dtype is not None
        else None
    )
    resolved_acc = _ACC_DTYPES[acc_dtype] if acc_dtype is not None else None
    if resolved_acc is None and (is_4bit or target_jnp is not None):
        resolved_acc = jnp.dtype(jnp.float32)

    if target_jnp is not None and _supports_target_bitcast_weight_dtype():
        gmm_kwargs: dict[str, object] = {
            "acc_dtype": resolved_acc,
            "target_bitcast_weight_dtype": target_jnp,
        }
        return gmm_plan_lib.RoutingGmmPlan(**gmm_kwargs), None

    fallback_bitcast = target_jnp
    if resolved_acc is None:
        return None, fallback_bitcast
    return gmm_plan_lib.RoutingGmmPlan(acc_dtype=resolved_acc), fallback_bitcast


def _scale_shapes(
    scale_ndim: int | None, *, has_tp: bool
) -> tuple[tuple[int, ...] | None, tuple[int, ...] | None]:
    """Returns representative scale shapes for PartitionSpec resolution."""
    match scale_ndim:
        case None:
            return None, None
        case 3:
            return (1, 1, 1), (1, 1, 1)
        case 4:
            # Under TP, each rank quantizes its local w2 slice independently, so
            # w2_scale is sharded along tp_axis on dim 1 even when local blocks == 1.
            return (1, 1, 1, 1), (1, 2 if has_tp else 1, 1, 1)
        case _:
            raise ValueError(
                f"Unsupported scale_ndim={scale_ndim}; expected None, 3, or 4."
            )


@functools.cache
def build_moe(
    *,
    mesh: Mesh,
    ep_axis: str | None,
    tp_axis: str | None,
    activation: str,
    sequence_parallel: bool,
    scale_ndim: int | None,
    moe_plan: plan.RoutingMoEPlan | None,
    target_bitcast_weight_dtype: str | None = None,
    acc_dtype: str | None = None,
) -> tuple[Callable[..., torch.Tensor], bool]:
    """Builds the routed experts of a model as a function of torch tensors.

    Args:
      mesh: One-axis mesh over the serving ranks.
      ep_axis: Mesh axis for expert parallelism, or None when not EP-sharded.
      tp_axis: Mesh axis for tensor parallelism, or None when not TP-sharded.
      activation: Activation of the experts.
      sequence_parallel: Whether the inputs and outputs are token sharded.
      scale_ndim: Scale tensor rank (3 for block-scaled, 4 for subchannel), or
        None for unquantized weights.
      moe_plan: Routing MoE's plan. None fields, or None, use its defaults.
      target_bitcast_weight_dtype: Optional 4-bit target dtype name (``"int4"``
        or ``"uint4"``) for zero-copy in-kernel VREG bitcast from a 4-bit
        carrier weight tensor.
      acc_dtype: Optional GMM accumulator dtype name (``"float32"`` or
        ``"bfloat16"``); defaults to ``"float32"`` for 4-bit weights.

    Returns:
      A ``(moe, reduce_output)`` pair where ``reduce_output`` reports whether
      the MoE op already reduces partial sums across ranks and ``moe`` accepts
      keyword-only arguments:
        hidden_states: [tokens, hidden].
        topk_weights: [tokens, topk].
        topk_ids: [tokens, topk], global expert ids.
        w1: [local_experts, hidden, 2 * local_intermediate].
        w2: [local_experts, local_intermediate, hidden].
        w1_scale: Optional scale, [local_experts, num_blocks, 1, 2 * inter] or
          [local_experts, scale_rows, 2 * inter].
        w2_scale: Optional scale, [local_experts, num_blocks, 1, hidden] or
          [local_experts, scale_rows, hidden].
        ep_shard_idx: Optional 1-element int32 EP shard index when ep_axis is
          set.
      Returns [tokens, hidden].
    """
    _validate_w4a8_args(
        target_bitcast_weight_dtype=target_bitcast_weight_dtype,
        acc_dtype=acc_dtype,
    )
    # A bit of workaround to fetch sharding information.
    resolved_plan = plan.ResolvedMoEPlan.create(moe_plan, x_dtype=jnp.bfloat16)
    has_reduction = ep_axis is not None or tp_axis is not None
    reduce_output = (
        not has_reduction or sequence_parallel or resolved_plan.remote_scatter
    )
    w1_scale_shape, w2_scale_shape = _scale_shapes(
        scale_ndim, has_tp=tp_axis is not None
    )
    cfg = config.RoutingMoEConfig.create(
        tp_axis=tp_axis,
        ep_axis=ep_axis,
        use_sp=sequence_parallel,
        reduce_output=reduce_output,
        activation=activation,
        plan=resolved_plan,
        mesh=mesh,
        w1_scale_shape=w1_scale_shape,
        w2_scale_shape=w2_scale_shape,
    )

    # pallas.jax_op passes all tensor inputs positionally.
    def routing_moe(  # noqa: PLR0917
        hidden_states: jnp.ndarray,
        topk_weights: jnp.ndarray,
        topk_indices: jnp.ndarray,
        w1: jnp.ndarray,
        w2: jnp.ndarray,
        w1_scale: jnp.ndarray | None,
        w2_scale: jnp.ndarray | None,
        ep_shard_idx: jnp.ndarray | None,
    ) -> jnp.ndarray:
        is_4bit = jax.dtypes.itemsize_bits(w1.dtype) == _W4_ITEMSIZE_BITS
        gmm_plan, fallback_bitcast = _resolve_gmm_plan(
            target_bitcast_weight_dtype=target_bitcast_weight_dtype,
            acc_dtype=acc_dtype,
            is_4bit=is_4bit,
        )
        token_plan = moe_plan
        if gmm_plan is not None:
            token_plan = (
                plan.RoutingMoEPlan(gmm_plan=gmm_plan)
                if token_plan is None
                else dataclasses.replace(token_plan, gmm_plan=gmm_plan)
            )
        logging.getLogger(f"vllm.{__name__}").info(
            "routing_moe traced for %s: mesh=%s, plan=%s",
            hidden_states.shape,
            mesh,
            token_plan,
        )
        return modular.routing_moe(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            w1=_maybe_bitcast_weight(w1, fallback_bitcast),
            w2=_maybe_bitcast_weight(w2, fallback_bitcast),
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            w1_bias=None,
            w2_bias=None,
            mesh=mesh,
            activation=cfg.activation,
            tp_axis=cfg.tp_axis,
            ep_axis=cfg.ep_axis,
            use_sp=cfg.use_sp,
            reduce_output=cfg.reduce_output,
            moe_plan=token_plan,
            ep_shard_idx=ep_shard_idx,
        )

    # Include the plan hash and sharding/scale tags so distinct ops get unique
    # registrations and compile-cache entries.
    plan_key = (moe_plan, target_bitcast_weight_dtype, acc_dtype)
    plan_hash = hashlib.sha256(repr(plan_key).encode()).hexdigest()[:8]
    tokens = "sp" if sequence_parallel else "replicated"
    sharding = f"ep_{ep_axis or 'none'}_tp_{tp_axis or 'none'}"
    scales = f"scale{scale_ndim}d" if scale_ndim is not None else "unquant"
    name = hashed_op_name("pallas::qwen4_exp_moe", Path(modular.__file__).parents[1])
    name = f"{name}_{activation}_{tokens}_{sharding}_{scales}_{plan_hash}"
    op = pallas.jax_op(
        name,
        routing_moe,
        mesh=mesh,
        input_partition_specs=(
            cfg.act_pspec,  # hidden_states
            cfg.act_pspec,  # topk_weights
            cfg.act_pspec,  # topk_indices
            cfg.w1_pspec,
            cfg.w2_pspec,
            cfg.w1_scale_pspec,
            cfg.w2_scale_pspec,
            cfg.ep_shard_idx_pspec,
        ),
        output_partition_specs=(cfg.out_pspec,),
    )

    def fake(
        hidden_states: torch.Tensor, *_inputs: torch.Tensor | None
    ) -> torch.Tensor:
        return torch.empty_like(hidden_states)

    op.register_fake(fake)

    def moe(
        *,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        w1_scale: torch.Tensor | None = None,
        w2_scale: torch.Tensor | None = None,
        ep_shard_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return op(
            hidden_states,
            topk_weights,
            topk_ids.to(torch.int32),
            w1,
            w2,
            w1_scale,
            w2_scale,
            None if ep_shard_idx is None else ep_shard_idx.reshape(1),
        )

    return moe, reduce_output
