"""Placement feasibility, wire volumes and bit-exact CPU conversion checks."""

from dataclasses import replace

import numpy as np
import pytest

from hetmesh.contract import (
    AdapterSpec,
    ClusterTopology,
    ConversionSite,
    CopyPath,
    DType,
    DirectionalVisibility,
    DispatchRecord,
    GpuCapability,
    GpuSpec,
    MobilityCapability,
    NicSpec,
    OrderingMode,
    TensorPlacement,
    TransformationCapability,
    Visibility,
)
from hetmesh.planner import (
    cast_fp16_to_bf16_trunc,
    cast_fp32_to_bf16_trunc,
    compute_row_scales_fp32,
    lower_dispatch_demands,
    lower_layout_demands,
    quantize_bf16_to_int8_per_row,
    resolve_conversions,
    resolve_demand_conversion,
)


def cluster(*adapters):
    def capability(adapter):
        return GpuCapability(
            DirectionalVisibility(Visibility.TENSOR, Visibility.TENSOR),
            MobilityCapability(CopyPath.D2D),
            OrderingMode.BLOCKING_SYNC,
            TransformationCapability((adapter,) if adapter else ()),
        )

    gpus = tuple(GpuSpec(i, "m", "n", "d", "nic", capability(a)) for i, a in enumerate(adapters))
    return ClusterTopology("test", gpus, (NicSpec("nic", "n", 0, 100),), (), 1, 100, 100)


def layout(adapter, sources=(0,), targets=(1,), axis=1):
    def placement(ranks, dtype):
        return TensorPlacement.from_sharding(
            (3, 16), (), tuple((r,) for r in ranks), dtype, reduction_axis=axis
        )

    return lower_layout_demands(
        placement(sources, adapter.src_dtype),
        placement(targets, adapter.dst_dtype),
        alignment_unit=6,
    )[0]


SHRINK = AdapterSpec("truncate", DType.FP32, DType.BF16, throughput_gbps=64, alignment_elements=4)
QUANT = AdapterSpec(
    "quantize",
    DType.BF16,
    DType.INT8,
    throughput_gbps=128,
    requires_reduction_axis_complete=True,
    companion_scale_dtype=DType.FP32,
)


def test_shrink_and_complete_side_requirement():
    demand = layout(SHRINK, (0, 1), (2,))
    (result,) = resolve_conversions((demand,), cluster(SHRINK, SHRINK, SHRINK))
    assert result.conversion_site is ConversionSite.SENDER
    assert (result.wire_bytes, result.pre_conversion_ratio, result.alignment_unit) == (96, 2, 24)
    result = resolve_demand_conversion(demand, cluster(SHRINK, None, SHRINK))
    assert result.conversion_site is ConversionSite.RECEIVER
    assert (result.wire_bytes, result.pre_conversion_ratio, result.alignment_unit) == (192, 1, 48)
    with pytest.raises(ValueError, match="common adapter"):
        resolve_demand_conversion(demand, cluster(None, SHRINK, None))


def test_widen_and_partial_receiver_support():
    adapter = replace(SHRINK, src_dtype=DType.BF16, dst_dtype=DType.FP32)
    demand = layout(adapter, targets=(1, 2))
    rx = resolve_demand_conversion(demand, cluster(adapter, adapter, adapter))
    assert rx.conversion_site is ConversionSite.RECEIVER and rx.wire_bytes == 96
    tx = resolve_demand_conversion(demand, cluster(adapter, None, adapter))
    assert tx.conversion_site is ConversionSite.SENDER and tx.pre_conversion_ratio == 0.5


@pytest.mark.parametrize(
    "rate,site", [(128, ConversionSite.SENDER), (129, ConversionSite.RECEIVER)]
)
def test_equal_width_bottleneck_and_fanout(rate, site):
    tx = replace(SHRINK, src_dtype=DType.FP16)
    rx = replace(tx, throughput_gbps=rate)
    result = resolve_demand_conversion(layout(tx, targets=(1, 2)), cluster(tx, rx, rx))
    assert result.conversion_site is site


def test_identity_and_conflicting_specs():
    identity = layout(replace(SHRINK, src_dtype=DType.BF16))
    assert resolve_demand_conversion(identity, cluster(None, None)) is identity
    mixed = replace(identity, slices=identity.slices + layout(SHRINK).slices)
    with pytest.raises(ValueError, match="incompatible"):
        resolve_demand_conversion(mixed, cluster(SHRINK, SHRINK))


def test_companion_scales_and_reduction_proof():
    topology = cluster(QUANT, QUANT, None)
    demand = layout(QUANT, (0, 1), (2,))
    result = resolve_demand_conversion(demand, topology, src_global_shape=(3, 16))
    assert result.adapter_name == "quantize"
    assert result.wire_bytes == 48 + 3 * 4
    assert result.pre_conversion_ratio == 96 / 60
    assert result == resolve_demand_conversion(
        demand, topology, complete_reduction_sources={0: True, 1: True}
    )
    for kwargs in (
        {},
        {"complete_reduction_sources": {0: True}},
        {"complete_reduction_sources": {0: True, 1: False}},
        {"src_global_shape": (3, 32)},
    ):
        with pytest.raises(ValueError, match="reduction"):
            resolve_demand_conversion(demand, topology, **kwargs)
    with pytest.raises(ValueError, match="reduction_axis"):
        resolve_demand_conversion(layout(QUANT, axis=None), topology, src_global_shape=(3, 16))


def test_split_axis_rejected_on_receiver():
    src = TensorPlacement(
        (2, 8), ((0, ((0, 2), (0, 4))), (1, ((0, 2), (4, 8)))), DType.BF16, reduction_axis=1
    )
    dst = TensorPlacement.from_sharding((2, 8), (), ((2,),), DType.INT8)
    with pytest.raises(ValueError, match="split reduction"):
        resolve_conversions(
            lower_layout_demands(src, dst), cluster(None, None, QUANT), src_global_shape=(2, 8)
        )


def test_dispatch_payload_and_unknown_scale_geometry():
    record = DispatchRecord(0, (1,), 0, (0,), 32, DType.FP32, DType.BF16)
    (demand,) = lower_dispatch_demands([record])
    assert resolve_demand_conversion(demand, cluster(SHRINK, None)).wire_bytes == 16
    scaled = replace(record, src_dtype=DType.BF16, dst_dtype=DType.INT8, reduction_axis=1)
    with pytest.raises(ValueError, match="row extent"):
        resolve_demand_conversion(
            lower_dispatch_demands([scaled])[0],
            cluster(QUANT, None),
            complete_reduction_sources={0: True},
        )


def test_bit_truncation_and_half_bit_patterns():
    words = np.array([0x3F80FFFF, 0x80000000, 0xC0101234, 0x7F800000], dtype=np.uint32)
    bits = cast_fp32_to_bf16_trunc(words.view(np.float32))
    assert bits.dtype == np.uint16
    np.testing.assert_array_equal(bits, [0x3F80, 0x8000, 0xC010, 0x7F80])
    half = np.array([0, 1, -2, 0.5], np.float16)
    for array in (half, half.view(np.uint16)):
        np.testing.assert_array_equal(cast_fp16_to_bf16_trunc(array), [0, 0x3F80, 0xC000, 0x3F00])


def test_zero_rows_round_to_even_and_saturation():
    bits = cast_fp32_to_bf16_trunc(np.array([[0, 0, 0, 0], [-254, 2, 3, 4]], np.float32))
    scales = compute_row_scales_fp32(bits)
    assert scales.dtype == np.float32
    np.testing.assert_array_equal(scales, [0, 2])
    result = quantize_bf16_to_int8_per_row(bits, scales)
    assert result.dtype == np.int8
    np.testing.assert_array_equal(result, [[0, 0, 0, 0], [-127, 1, 2, 2]])
    values = np.array([[np.nan, np.inf, -np.inf, 400, -400, 0.5, 1.5, 2.5]], np.float32)
    result = quantize_bf16_to_int8_per_row(cast_fp32_to_bf16_trunc(values), np.ones(1, np.float32))
    np.testing.assert_array_equal(result, [[0, 0, 0, 127, -127, 0, 2, 2]])
