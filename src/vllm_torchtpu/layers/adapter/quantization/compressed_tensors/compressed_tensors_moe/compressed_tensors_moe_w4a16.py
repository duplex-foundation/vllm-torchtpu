# Copyright 2025 Google LLC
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
"""TPU W4A16 MoE implementation for Compressed Tensors.

This class supprts W4A16 and W4A8 quantization scheme where weights are quantized in
int4 format.
"""

import ctypes
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import torch
from compressed_tensors.quantization import QuantizationArgs
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    RoutedExperts,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import (  # noqa: E501
    CompressedTensorsWNA16MoEMethod,
)
from vllm.model_executor.utils import set_weight_attrs

import vllm_torchtpu.envs as envs
from vllm_torchtpu.layers.adapter import moe_routing
from vllm_torchtpu.layers.adapter.fused_moe import (
    TpuMoEActivationMixin,
    fused_moe_gmm,
    prebuild_fused_moe_kernel,
)
from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
    enable_pipelined_collective_and_compute,
    pipelined_fused_moe_gmm,
)
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.utils import (  # noqa: E501
    get_cpu_weight_loader_hook,
    release_memory_to_os,
    requantize_int4_to_fp4_weights,
    requantize_int4_weights,
)
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

_repack_int4_packed_to_fp4_carrier_op: object | None = None
_concat_fp4_pair_op: object | None = None


def _concat_fp4_experts(chunks: list[torch.Tensor]) -> torch.Tensor:
    """Concatenates float4_e2m1fn_x2 expert chunks via pairwise tree reduction."""
    if len(chunks) == 1:
        return chunks[0]
    if chunks[0].device.type == "cpu":
        return torch.cat([c.view(torch.uint8) for c in chunks], dim=0).view(
            torch.float4_e2m1fn_x2
        )
    global _concat_fp4_pair_op
    if _concat_fp4_pair_op is None:
        from torch_tpu._internal import pallas

        def _cat2(a: jax.Array, b: jax.Array) -> jax.Array:
            return jnp.concatenate([a, b], axis=0)

        op = pallas.jax_op("pallas::w4a16_fp4_concat_experts_pair", _cat2)
        op.register_fake(
            lambda a, b: torch.empty(
                (a.shape[0] + b.shape[0], *a.shape[1:]),
                dtype=a.dtype,
                device=a.device,
            )
        )
        _concat_fp4_pair_op = op
    cur = list(chunks)
    while len(cur) > 1:
        nxt: list[torch.Tensor] = []
        for i in range(0, len(cur), 2):
            if i + 1 < len(cur):
                nxt.append(_concat_fp4_pair_op(cur[i], cur[i + 1]))  # type: ignore[misc]
            else:
                nxt.append(cur[i])
        cur = nxt
    return cur[0]


def _repack_signed_int4_int32_to_fp4_carrier(
    w_packed_s4: torch.Tensor,
    target_device: torch.device,
    chunk_experts: int = 64,
) -> torch.Tensor:
    """Bit-repack [E, N, K/8] signed-nibble int32 -> [E, K, N/2] float4_e2m1fn_x2.

    Performs pure bit unpacking/transposing with zero dequantization or
    requantization, chunked along experts to bound peak TPU HBM.
    """
    num_experts, n_dim, k_div_8 = w_packed_s4.shape
    k_dim = k_div_8 * 8
    if n_dim % 2 != 0:
        raise ValueError(
            f"routing_moe INT4 carrier packing requires even N dim, got {n_dim}."
        )

    if target_device.type == "cpu":
        shifts = torch.arange(0, 32, 4, dtype=torch.int32)
        nibbles = ((w_packed_s4.unsqueeze(-1) >> shifts) & 0xF).reshape(
            num_experts, n_dim, k_dim
        )
        nibbles_kn = nibbles.transpose(1, 2).contiguous().to(torch.uint8)
        low = nibbles_kn[..., 0::2] & 0x0F
        high = (nibbles_kn[..., 1::2] & 0x0F) << 4
        return (low | high).contiguous().view(torch.float4_e2m1fn_x2)

    global _repack_int4_packed_to_fp4_carrier_op
    if _repack_int4_packed_to_fp4_carrier_op is None:
        from torch_tpu._internal import pallas

        def _repack_fn(x: jax.Array) -> jax.Array:
            # x: [e, N, K//8] int32 holding 8 two's-complement signed 4-bit
            # nibbles in little-endian order along K.
            shifts = jnp.arange(0, 32, 4, dtype=jnp.int32)
            u4 = (x[..., None] >> shifts) & 0xF
            s4 = jnp.where(u4 >= 8, u4 - 16, u4).reshape(
                x.shape[0], x.shape[1], x.shape[2] * 8
            )
            return jax.lax.bitcast_convert_type(
                jnp.transpose(s4, (0, 2, 1)).astype(jnp.int4),
                jnp.float4_e2m1fn,
            )

        op = pallas.jax_op("pallas::repack_ct_int4_to_fp4_carrier", _repack_fn)
        op.register_fake(
            lambda x: torch.empty(
                (x.shape[0], x.shape[2] * 8, x.shape[1] // 2),
                dtype=torch.float4_e2m1fn_x2,
                device=x.device,
            )
        )
        _repack_int4_packed_to_fp4_carrier_op = op

    chunks: list[torch.Tensor] = []
    for start in range(0, num_experts, chunk_experts):
        end = min(start + chunk_experts, num_experts)
        sub_dev = w_packed_s4[start:end].contiguous().to(target_device)
        out_chunk = _repack_int4_packed_to_fp4_carrier_op(sub_dev)  # type: ignore[misc]
        synchronize_tensors([out_chunk])
        del sub_dev
        chunks.append(out_chunk)
    return _concat_fp4_experts(chunks)

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.utils import (  # noqa: E501
        StagedParameter,
    )
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts


class VllmCompressedTensorsW4A16MoEMethod(
    TpuMoEActivationMixin, CompressedTensorsWNA16MoEMethod
):
    """TPU compressed-tensors packed-weight W4 MoE implementation."""

    _PACKED_WEIGHT_NAMES = (
        "w13_weight_packed",
        "w2_weight_packed",
    )

    _INT4_SIGN_XOR = ctypes.c_int32(0x88888888).value

    def __init__(
        self,
        weight_quant: QuantizationArgs,
        input_quant: QuantizationArgs | None,
        moe: FusedMoEConfig,
        layer_name: str | None = None,
        w2_weight_quant: QuantizationArgs | None = None,
    ):
        # Skip CompressedTensorsWNA16MoEMethod.__init__ (GPU backend assertion)
        FusedMoEMethodBase.__init__(self, moe)
        self.weight_quant = weight_quant
        self.w2_weight_quant = w2_weight_quant or weight_quant
        self.input_quant = input_quant
        self.num_bits = int(getattr(weight_quant, "num_bits", 4))
        # vLLM types packed_factor as Fraction; the TPU kernel uses an int.
        # pyrefly: ignore[bad-assignment]
        self.packed_factor = 32 // self.num_bits
        self.strategy = getattr(weight_quant, "strategy", "group")
        self.w2_strategy = getattr(self.w2_weight_quant, "strategy", "group")
        self.symmetric = bool(getattr(weight_quant, "symmetric", True))
        self.actorder = getattr(weight_quant, "actorder", None)
        group_size = getattr(weight_quant, "group_size", None)
        self.group_size = -1 if group_size is None else int(group_size)
        w2_group_size = getattr(self.w2_weight_quant, "group_size", None)
        self.w2_group_size = -1 if w2_group_size is None else int(w2_group_size)
        self.is_transposed = True
        self._use_fp4_carrier_for_int4 = False

        # State the skipped upstream __init__ would have produced by selecting
        # a GPU/CPU WNA16 backend. The TPU path runs its own GMM kernel and has
        # no upstream backend, but several inherited members
        # (get_fused_moe_quant_config, supports_eplb, _setup_kernel,
        # process_weights_after_loading, ...) read these unconditionally.
        # Leaving them unset surfaces as
        #   AttributeError: ... has no attribute 'wna16_backend'
        # as soon as vLLM calls any inherited hook we do not override (seen
        # with Kimi-K2.x on vLLM 0.29, whose MoERunner calls
        # get_fused_moe_quant_config on the first forward).
        # vLLM types wna16_backend and experts_cls as non-optional because the
        # upstream __init__ always picks a GPU/CPU backend; TPU uses neither.
        # pyrefly: ignore[bad-assignment]
        self.wna16_backend = None
        # pyrefly: ignore[bad-assignment]
        self.experts_cls = None
        self.is_marlin = False
        self.input_dtype = torch.bfloat16
        self.moe_kernel = None

    def enable_routing_moe_int4_carrier(self) -> None:
        """Pack pre-quantized INT4 weights as float4_e2m1fn_x2 for routing_moe."""
        self._use_fp4_carrier_for_int4 = True

    @property
    def routing_moe_target_bitcast_weight_dtype(self) -> str | None:
        """Target 4-bit weight dtype name when carried as float4_e2m1fn_x2."""
        return "int4" if self._use_fp4_carrier_for_int4 else None

    @property
    def routing_moe_acc_dtype(self) -> str | None:
        """Preferred Tokamax routing_gmm accumulator dtype name."""
        return "float32"

    @property
    def is_monolithic(self) -> bool:
        return True

    # The TPU path has no upstream MoE backend that could rebalance experts.
    # RoutedExperts.__init__ asks this when EPLB is enabled.
    @property
    def supports_eplb(self) -> bool:
        return False

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        # vLLM 0.29's MoERunner._forward_impl calls
        # RoutedExperts._ensure_moe_quant_config_init -> this hook on the first
        # forward. The inherited version keys on self.wna16_backend to pick a
        # Humming vs. WNA16 config for an upstream modular kernel. The
        # monolithic TPU path consumes no FusedMoEQuantConfig (apply_monolithic
        # passes the packed weights and scales straight to fused_moe_gmm), so
        # mirror the other TPU MoE methods (fp8, nvfp4) and report none.
        return None

    @property
    def supports_internal_mk(self) -> bool:
        # We need to take control of collective communication (AllGather/ReduceScatter)
        # to pipeline them with MoE computation when chunking is enabled.
        return enable_pipelined_collective_and_compute()

    @staticmethod
    def _loaded_data(parameter: torch.nn.Parameter) -> torch.Tensor:
        """Return checkpoint scratch data or an already-materialized weight."""
        scratch = getattr(parameter, "_cpu_scratch", None)
        return parameter.data if scratch is None else scratch.data

    def _validate_w4a16_scheme(self) -> None:
        for scheme in (self.weight_quant, self.w2_weight_quant):
            num_bits = int(scheme.num_bits)
            quant_type = getattr(scheme, "type", None)
            if (
                quant_type is None
                or "int" not in str(quant_type).lower()
                or num_bits != 4
            ):
                raise NotImplementedError(
                    "TPU W4A16 MoE supports integer INT4 weights only; "
                    f"received quantization type {quant_type!r}. num_bits {num_bits}"
                )

            if not bool(getattr(scheme, "symmetric", False)):
                raise NotImplementedError(
                    "TPU W4A16 MoE currently supports symmetric INT4 only."
                )

    def _validate_int32_weight_carriers(self, layer: torch.nn.Module) -> None:
        for param_name in self._PACKED_WEIGHT_NAMES:
            if not hasattr(layer, param_name):
                raise ValueError(f"Missing required W4A16 parameter: {param_name}.")

            param = getattr(layer, param_name)

            if param.dtype != torch.int32:
                raise NotImplementedError(
                    "TPU W4A16 MoE requires INT4 weights packed in INT32; "
                    f"{param_name} has dtype {param.dtype}."
                )

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Bypass upstream create weights method as well
        # to prevent upfront TPU HBM pre-allocation during weight creation,
        # which leads to OOM during weight loading from GCS Streamer/HF without EP
        layer = cast("TpuRoutedExperts", layer)
        self._validate_w4a16_scheme()

        if self.strategy == "channel":
            num_groups_w13 = 1
        else:
            if self.group_size is None or self.group_size <= 0:
                raise ValueError(f"Invalid group_size for W4A16 MoE: {self.group_size}")
            if hidden_size % self.group_size != 0:
                raise ValueError(
                    f"hidden_size ({hidden_size}) must be divisible by "
                    f"group_size ({self.group_size})"
                )
            num_groups_w13 = hidden_size // self.group_size

        if self.w2_strategy == "channel":
            num_groups_w2 = 1
        else:
            if self.w2_group_size is None or self.w2_group_size <= 0:
                raise ValueError(
                    f"Invalid w2 group_size for W4A16 MoE: {self.w2_group_size}"
                )
            if intermediate_size_per_partition % self.w2_group_size != 0:
                raise ValueError(
                    f"intermediate_size_per_partition "
                    f"({intermediate_size_per_partition}) must be divisible by "
                    f"w2 group_size ({self.w2_group_size})"
                )
            num_groups_w2 = intermediate_size_per_partition // self.w2_group_size

        layer.num_groups_w13 = num_groups_w13
        layer.num_groups_w2 = num_groups_w2

        orig_loader = extra_weight_attrs.get("weight_loader")

        # Inject our optimized TPU CPU weight loader hook
        extra_weight_attrs["weight_loader"] = get_cpu_weight_loader_hook(
            layer, orig_loader, self.moe.tp_size, self.moe.tp_rank
        )

        extra_weight_attrs.update(
            {"is_transposed": self.is_transposed, "quant_method": self.strategy}
        )

        w13_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        w13_shape = (
            num_experts,
            hidden_size // self.packed_factor,
            w13_shards * intermediate_size_per_partition,
        )
        w2_shape = (
            num_experts,
            intermediate_size_per_partition // self.packed_factor,
            hidden_size,
        )
        w13_scale_shape = (
            num_experts,
            num_groups_w13,
            w13_shards * intermediate_size_per_partition,
        )
        w2_scale_shape = (num_experts, num_groups_w2, hidden_size)

        for name, shape, dtype in [
            ("w13_weight_packed", w13_shape, torch.int32),
            ("w2_weight_packed", w2_shape, torch.int32),
            ("w13_weight_scale", w13_scale_shape, params_dtype),
            ("w2_weight_scale", w2_scale_shape, params_dtype),
        ]:
            param = cast(
                "StagedParameter",
                torch.nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False),
            )
            param._orig_shape = shape
            layer.register_parameter(name, param)
            set_weight_attrs(param, extra_weight_attrs)

        w13_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w13_weight_shape", w13_weight_shape)
        set_weight_attrs(w13_weight_shape, extra_weight_attrs)

        w2_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w2_weight_shape", w2_weight_shape)
        set_weight_attrs(w2_weight_shape, extra_weight_attrs)

        self._validate_int32_weight_carriers(layer)

    def _process_single_weight_pair(
        self,
        packed_param: torch.nn.Parameter,
        scale_param: torch.nn.Parameter,
        requant_block: int | None,
        in_group_size: int | None,
        target_dtype: jax.typing.DTypeLike,
    ) -> None:
        target_device = packed_param.device
        w_raw = self._loaded_data(packed_param).to(target_device)
        s_raw = self._loaded_data(scale_param).to(target_device)

        if hasattr(packed_param, "_cpu_scratch"):
            delattr(packed_param, "_cpu_scratch")
        if hasattr(scale_param, "_cpu_scratch"):
            delattr(scale_param, "_cpu_scratch")

        if target_dtype == jnp.float4_e2m1fn:
            block = requant_block or in_group_size or 64
            w_raw, s_raw = requantize_int4_to_fp4_weights(
                w_raw,
                s_raw,
                block,
                in_group_size=in_group_size or block,
            )
            w_out = w_raw.transpose(-2, -1).contiguous() if w_raw.dim() >= 2 else w_raw
            s_out = s_raw.transpose(-2, -1).contiguous() if s_raw.dim() >= 2 else s_raw
        else:
            # 1. Optional Block-Wise Requantization (100% on TPU)
            if requant_block is not None and in_group_size is not None:
                w_raw, s_raw = requantize_int4_weights(
                    w_raw,
                    s_raw,
                    requant_block,
                    in_group_size=in_group_size,
                )

            # 2. Standard W4A16 Layout & Sign Preparation (Common to All Paths)
            w_raw.bitwise_xor_(self._INT4_SIGN_XOR)
            w_out = w_raw.transpose(-2, -1).contiguous() if w_raw.dim() >= 2 else w_raw
            s_out = s_raw.transpose(-2, -1).contiguous() if s_raw.dim() >= 2 else s_raw

        packed_param.data = w_out
        scale_param.data = s_out

        del w_raw, s_raw, w_out, s_out

    def _process_routing_moe_weights(self, layer: "TpuRoutedExperts") -> None:
        """Repack pre-quantized INT4 checkpoint weights into routing_moe layout.

        Skips all dequantization and requantization: flips the offset-8 sign bit
        via XOR 0x88888888, pads intermediate dims to 128-alignment, and bit-repacks
        into Tokamax routing_moe's float4_e2m1fn_x2 carrier with float32 4D scales.
        """
        activation_str = self._set_tpu_activation(layer)
        target_device = layer.w13_weight_packed.device

        w13_raw = self._loaded_data(layer.w13_weight_packed)
        s13_raw = self._loaded_data(layer.w13_weight_scale)
        w2_raw = self._loaded_data(layer.w2_weight_packed)
        s2_raw = self._loaded_data(layer.w2_weight_scale)

        for p in (
            layer.w13_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_packed,
            layer.w2_weight_scale,
        ):
            if hasattr(p, "_cpu_scratch"):
                delattr(p, "_cpu_scratch")

        # 1. Convert offset-8 nibbles [0..15] to 2's-complement signed INT4 [-8..7]
        # so zero padding is simply 0x00000000.
        w13_s4 = w13_raw.bitwise_xor(self._INT4_SIGN_XOR)
        w2_s4 = w2_raw.bitwise_xor(self._INT4_SIGN_XOR)
        del w13_raw, w2_raw

        if activation_str == "swigluoai":
            w13_s4 = torch.cat([w13_s4[:, ::2, :], w13_s4[:, 1::2, :]], dim=1)
            s13_raw = torch.cat([s13_raw[:, ::2, :], s13_raw[:, 1::2, :]], dim=1)

        # 2. Pad intermediate dim to 128 alignment for TPU MXU tiling (matches fp8.py).
        half = w13_s4.shape[1] // 2
        aligned_half = (half + 127) // 128 * 128
        if aligned_half != half:
            pad_n = aligned_half - half
            pad_w = w13_s4.new_zeros(w13_s4.shape[0], pad_n, w13_s4.shape[2])
            w13_s4 = torch.cat(
                [w13_s4[:, :half, :], pad_w, w13_s4[:, half:, :], pad_w], dim=1
            ).contiguous()
            pad_s = s13_raw.new_zeros(s13_raw.shape[0], pad_n, s13_raw.shape[2])
            s13_raw = torch.cat(
                [s13_raw[:, :half, :], pad_s, s13_raw[:, half:, :], pad_s], dim=1
            ).contiguous()

        inter = w2_s4.shape[2] * self.packed_factor
        aligned_inter = (inter + 127) // 128 * 128
        if aligned_inter != inter:
            if s2_raw.shape[2] != 1:
                raise ValueError(
                    "Pre-quantized routing_moe w2 padding requires per-channel w2 "
                    f"scales when intermediate_size_per_partition ({inter}) is not "
                    f"128-aligned; got w2 scale groups={s2_raw.shape[2]}."
                )
            pad_k_words = (aligned_inter - inter) // self.packed_factor
            pad_w2 = w2_s4.new_zeros(w2_s4.shape[0], w2_s4.shape[1], pad_k_words)
            w2_s4 = torch.cat([w2_s4, pad_w2], dim=2).contiguous()

        # 3. Bit-repack [E, N, K/8] -> [E, K, N/2] float4_e2m1fn_x2 and 4D scales.
        w13_carrier = _repack_signed_int4_int32_to_fp4_carrier(w13_s4, target_device)
        del w13_s4
        w13_scale = fresh_buffer(
            s13_raw.transpose(1, 2)
            .contiguous()
            .to(dtype=torch.float32, device=target_device)
            .unsqueeze(2)
        )
        del s13_raw

        w2_carrier = _repack_signed_int4_int32_to_fp4_carrier(w2_s4, target_device)
        del w2_s4
        w2_scale = fresh_buffer(
            s2_raw.transpose(1, 2)
            .contiguous()
            .to(dtype=torch.float32, device=target_device)
            .unsqueeze(2)
        )
        del s2_raw

        for old_attr in (
            "w13_weight_packed",
            "w2_weight_packed",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_shape",
            "w2_weight_shape",
        ):
            if hasattr(layer, old_attr):
                delattr(layer, old_attr)

        layer.w13_weight = torch.nn.Parameter(w13_carrier, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_carrier, requires_grad=False)
        layer.w13_weight_scale_inv = torch.nn.Parameter(w13_scale, requires_grad=False)
        layer.w2_weight_scale_inv = torch.nn.Parameter(w2_scale, requires_grad=False)
        layer.w13_bias = None
        layer.w2_bias = None
        layer._rhs_quant_dtype = jnp.int4

        if layer.w13_weight.device.type == "tpu":
            synchronize_tensors(
                [
                    layer.w13_weight,
                    layer.w2_weight,
                    layer.w13_weight_scale_inv,
                    layer.w2_weight_scale_inv,
                ]
            )
        release_memory_to_os()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Process W4 MoE weights after loading.
        Loads weight and transposes it to match the layout required by gmm_v2.
        [E,N,K/8] -> [E,K/8,N] for INT4 or [E,K/2,N] for FP4.
        For INT4: performs bitwise xor to flip the sign bit.
        Copies weight from cpu to tpu
        """
        layer = cast("TpuRoutedExperts", layer)
        self._validate_w4a16_scheme()
        self._validate_int32_weight_carriers(layer)

        if self._use_fp4_carrier_for_int4:
            self._process_routing_moe_weights(layer)
            return

        in_group_size = getattr(self.weight_quant, "group_size", None)
        in_group_size = int(in_group_size) if in_group_size is not None else None

        requant_block = envs.MOE_REQUANTIZE_BLOCK_SIZE
        requant_block = (
            int(requant_block)
            if (requant_block is not None and in_group_size is not None)
            else None
        )

        target_dtype_str = (envs.MOE_REQUANTIZE_WEIGHT_DTYPE or "").lower()
        if target_dtype_str in ("fp4", "float4_e2m1fn", "mxfp4", "nvfp4", "float4"):
            layer._rhs_quant_dtype = jnp.float4_e2m1fn
        else:
            layer._rhs_quant_dtype = jnp.int4

        # 1. Process both projection pairs (w13 gate/up and w2 down)
        for packed, scale in [
            (layer.w13_weight_packed, layer.w13_weight_scale),
            (layer.w2_weight_packed, layer.w2_weight_scale),
        ]:
            self._process_single_weight_pair(
                packed,
                scale,
                requant_block,
                in_group_size,
                layer._rhs_quant_dtype,
            )

        # 2. Alias primary weight if the layer defines a .weight attribute
        if hasattr(layer, "weight"):
            layer.weight = layer.w13_weight_packed
        layer.w13_bias = None
        layer.w2_bias = None

        release_memory_to_os()

        activation_str = self._set_tpu_activation(layer)
        moe_routing.register_experts_start_buffer(
            layer, device=layer.w13_weight_packed.device
        )
        prebuild_fused_moe_kernel(
            topk_weights_float32=self._tpu_topk_weights_float32,
            topk=layer.moe_config.experts_per_token,
            activation=activation_str,
            use_ep=layer.moe_config.moe_parallel_config.use_ep,
            rhs_quant_dtype=layer._rhs_quant_dtype,
        )

    def apply_monolithic(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        layer = cast("TpuRoutedExperts", layer)
        activation_str = self._tpu_activation_str
        assert activation_str is not None, (
            "[moe] process_weights_after_loading did not run for this layer"
        )

        # Quantization-independent routing decision (simulation override ->
        # custom_routing_function -> select_experts); shared across all TPU MoE
        # methods so the routing-simulation hook lives in exactly one place.
        topk_weights, topk_ids = moe_routing.route(
            layer,
            x,
            router_logits,
            topk_weights_float32=self._tpu_topk_weights_float32,
        )

        kwargs = {
            "topk_weights_float32": self._tpu_topk_weights_float32,
            "hidden_states": x,
            "w1": layer.w13_weight_packed,
            "w2": layer.w2_weight_packed,
            "w1_scale": layer.w13_weight_scale,
            "w2_scale": layer.w2_weight_scale,
            "w1_bias": None,
            "w2_bias": None,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "experts_start": layer._experts_start,
            "topk": layer.moe_config.experts_per_token,
            "activation": activation_str,
            "rhs_quant_dtype": getattr(layer, "_rhs_quant_dtype", jnp.int4),
        }
        if enable_pipelined_collective_and_compute():
            return pipelined_fused_moe_gmm(
                **kwargs,
                is_sequence_parallel=layer.moe_config.is_sequence_parallel,
            )

        return fused_moe_gmm(**kwargs)
