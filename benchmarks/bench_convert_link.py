"""Compile and verify one-way transfers with fused sender conversion."""

import numpy as np

from _common import cluster, host, launch, measure, parser, upload
from hetmesh.contract import AdapterSpec, DType, TensorPlacement
from hetmesh.planner import (
    PlanCompiler, cast_fp16_to_bf16_trunc, cast_fp32_to_bf16_trunc,
    compute_row_scales_fp32, quantize_bf16_to_int8_per_row,
)
from hetmesh.runtime import lower_plan_to_program


CASES = {
    "BF16": (DType.BF16, DType.BF16, None),
    "FP16->BF16": (DType.FP16, DType.BF16, "fp16_to_bf16"),
    "FP32->BF16": (DType.FP32, DType.BF16, "fp32_to_bf16"),
    "BF16->INT8": (DType.BF16, DType.INT8, "bf16_to_int8_per_row"),
}


def compile_link(shape, case):
    src, dst, name = CASES[case]
    scaled = dst is DType.INT8
    adapters = () if not name else (AdapterSpec(
        name, src, dst, throughput_gbps=800, requires_reduction_axis_complete=scaled,
        companion_scale_dtype=DType.FP32 if scaled else None,
    ),)

    def placement(rank, dtype):
        return TensorPlacement.from_sharding(shape, (), ((rank,),), dtype, reduction_axis=1)

    plan = PlanCompiler().compile_layout(
        placement(0, src), placement(1, dst), cluster([0], [1], adapters)
    )
    row_bytes = shape[1] * dst.itemsize + 4 * scaled
    chunk = (1 << 20) // row_bytes * row_bytes
    programs = [lower_plan_to_program(plan, rank, chunk_bytes=chunk) for rank in (0, 1)]
    send, recv = (p.ops[0] for p in programs)
    expected = shape[0] * row_bytes
    for op in (send, recv):
        if op.total_bytes != expected or op.requires_scale != scaled:
            raise RuntimeError("incorrect payload or companion scale volume")
    if send.adapter_name != name or send.chunk_count != recv.chunk_count:
        raise RuntimeError("inconsistent conversion or chunk schedule")
    return programs


def reference(src, x):
    if src == "FP32->BF16":
        return cast_fp32_to_bf16_trunc(x), None
    if src == "FP16->BF16":
        return cast_fp16_to_bf16_trunc(x), None
    if src == "BF16->INT8":
        scales = compute_row_scales_fp32(x)
        return quantize_bf16_to_int8_per_row(x, scales), scales
    return x, None


def inputs(shape, case):
    x = np.random.default_rng(7).standard_normal(shape, dtype=np.float32)
    x[0] = 0
    if case.startswith("BF16"):
        x = cast_fp32_to_bf16_trunc(x)
    if case.startswith("FP16"):
        x = x.astype(np.float16)
    return x, *reference(case, x)


def main():
    p = parser(__doc__)
    p.add_argument("--plan-only", "--dry-run", action="store_true")
    p.add_argument("--bytes", type=int, default=64 << 20, help="logical BF16 tensor size")
    p.add_argument("--width", type=int, default=4096, help="elements per row")
    a = p.parse_args()
    if not 0 < a.width <= (1 << 19) or a.width % 4 or a.bytes <= 0 or a.bytes % (2 * a.width):
        p.error("use complete BF16 rows of at most 1 MiB with width divisible by four")
    shape = (a.bytes // (2 * a.width), a.width)
    programs = {case: compile_link(shape, case) for case in CASES}
    if a.plan_only:
        for case, (sender, _) in programs.items():
            x, y, scales = inputs(shape, case)
            op, = sender.ops
            row = y.strides[0] + (4 if scales is not None else 0)
            rows = op.chunk_bytes // row
            if not rows or op.chunk_bytes % row:
                raise RuntimeError("chunk splits a row")
            for i in range(0, len(x), rows):
                block, scale = reference(case, x[i:i + rows])
                np.testing.assert_array_equal(block, y[i:i + rows])
                if scale is not None:
                    np.testing.assert_array_equal(scale, scales[i:i + rows])
            print(f"{case} wire_bytes={op.total_bytes} chunks={op.chunk_count} verified")
        return
    if a.device == "cpu":
        p.error("use --plan-only for CPU verification")

    def replay(rank, group, ep, pg):
        import hetmesh.torch as hmt

        results = []
        for case, pair in programs.items():
            x, y, scales = inputs(shape, case)
            op, = pair[rank].ops
            data = upload(a, (x if rank == 0 else np.zeros_like(y)).view(np.uint8))
            fields = {"src" if rank == 0 else "dst": data}
            if rank == 1 and scales is not None:
                fields["scales"] = upload(a, np.zeros_like(scales))
            prepared = hmt.prepare(pair[rank], {op.op_id: fields}, group=pg)
            results.append(measure(a, group, lambda: hmt.m2n(prepared, group=pg)))
            if rank == 1:
                np.testing.assert_array_equal(host(data).view(y.dtype), y)
                if scales is not None:
                    np.testing.assert_array_equal(host(fields["scales"]), scales)
        return results

    times = launch(a, 2, replay)
    if times is not None:
        for case, values in zip(CASES, times):
            print(f"{case} P50={np.median(values):.3f} ms verified")


if __name__ == "__main__":
    main()
