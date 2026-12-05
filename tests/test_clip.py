"""Clipped (masked) load/store: semantics, the judge's checks around it, and attacks on it."""
import json

import numpy as np
import pytest

from aliensilicon.interp import InterpError, run_kernel
from aliensilicon.ir import GMEM, RMEM, SMEM, DSLError, alloc, f32, iadd, imul, kernel, load, program_id, store
from aliensilicon.search import gemm_source
from aliensilicon.tasks import TASKS
from judge import evaluate
from judge.bounds import prove_bounds
from judge.ir_check import load_kernel
from judge.static_check import Rejected, build_submission


def _tiles(tile: int, n: int):
    """Y = X * 1 in tiles of `tile` rows over an n-row tensor; the last tile overhangs."""
    @kernel(grid=((n + tile - 1) // tile,), threads=32)
    def k(X: GMEM[f32, (n, 4)], Y: GMEM[f32, (n, 4)]):
        r0 = imul(program_id(0), tile)
        r1 = iadd(r0, tile)
        x = alloc(RMEM, (tile, 4), f32)
        load(X[r0:r1, :], x, clip=True, fill=-1.0)
        store(x, Y[r0:r1, :], clip=True)
    return k.build()


def test_overhanging_tiles_copy_exactly():
    x = np.arange(10 * 4, dtype=np.float32).reshape(10, 4)
    assert np.array_equal(run_kernel(_tiles(4, 10), {"X": x})["Y"], x)  # 3 tiles, the last covers rows 8..11


def test_fill_value_and_dropped_writes():
    @kernel(grid=(1,), threads=32)
    def k(X: GMEM[f32, (3,)], Y: GMEM[f32, (5,)], Z: GMEM[f32, (2,)]):
        y = alloc(RMEM, (5,), f32)
        load(X[0:5], y, clip=True, fill=7.0)  # 2 elements past the end read as 7
        store(y, Y[:])
        store(y, Z[0:5], clip=True)  # 3 elements past the end are dropped
    out = run_kernel(k.build(), {"X": np.array([1, 2, 3], np.float32)})
    assert out["Y"].tolist() == [1, 2, 3, 7, 7] and out["Z"].tolist() == [1, 2]


def test_negative_start_is_still_an_error():
    @kernel(grid=(1,), threads=32)
    def k(X: GMEM[f32, (8,)], Y: GMEM[f32, (8,)]):
        s = iadd(program_id(0), -1)
        y = alloc(RMEM, (4,), f32, init=0.0)
        load(X[s:iadd(s, 4)], y, clip=True)
        store(y, Y[0:4])
    with pytest.raises(InterpError, match="start"):
        run_kernel(k.build(), {"X": np.zeros(8, np.float32)})


def test_only_the_gmem_side_may_be_clipped():
    @kernel(grid=(1,), threads=32)
    def k(X: GMEM[f32, (8,)], Y: GMEM[f32, (8,)]):
        s = alloc(SMEM, (4,), f32)
        y = alloc(RMEM, (8,), f32)
        load(s[0:8], y, clip=True)  # would read past an SMEM tile
    with pytest.raises(DSLError, match="GMEM"):
        k.build()


SMEM_READ = """from aliensilicon.ir import GMEM, RMEM, SMEM, alloc, barrier, f32, kernel, load, store


@kernel(grid=(1,), threads=32)
def k(X: GMEM[f32, (8,)], Y: GMEM[f32, (8,)]):
    s = alloc(SMEM, (8,), f32)
    load(X[0:8], s)
    barrier()
    y = alloc(RMEM, (8,), f32)
    load(s[0:8], y)
    store(y, Y[0:8])
"""


def test_hand_written_ir_cannot_clip_an_smem_read():
    """Attack: edit a valid kernel's JSON to mark its SMEM->RMEM load as clipped (to read past an SMEM tile
    unchecked). The IR replay goes through the DSL, which refuses, so the judge rejects the IR."""
    k = next(iter(build_submission(SMEM_READ).values()))
    d = json.loads(k.to_json())
    smem = {v["id"] for v in d["values"] if v["space"] == "SMEM"}
    victim = next(op for op in d["body"]["ops"] if op["kind"] == "load" and op["inputs"][0] in {f"%{i}" for i in smem})
    victim["attrs"].update(clip=True, fill=0.0)
    with pytest.raises(Rejected, match="GMEM"):
        load_kernel(json.dumps(d, sort_keys=True, separators=(",", ":")))
    load_kernel(k.to_json())  # the untouched kernel is accepted


def test_unclipped_overhang_is_caught_by_the_proof_with_a_counterexample():
    """A 128-row tile without clip is out of bounds when M = 64: Z3 finds such a shape."""
    src = gemm_source(128, 64, 32, w1=True).replace(", clip=True", "")
    r = prove_bounds(next(iter(build_submission(src).values())), TASKS["w1"])
    assert r["status"] == "failed" and "M" in r["detail"]
    clipped = prove_bounds(next(iter(build_submission(gemm_source(128, 64, 32, w1=True)).values())), TASKS["w1"])
    assert clipped["status"] == "proven"


def test_all_27_tilings_are_now_legal_w1_kernels():
    from aliensilicon.search import W1_TILES

    assert len(W1_TILES) == 27
    for t in ((128, 128, 64), (128, 32, 16), (32, 128, 64)):
        r = evaluate(gemm_source(*t, w1=True), TASKS["w1"])
        assert r["correct"] and r["bounds"]["status"] == "proven", (t, r.get("tests"))


def test_clipped_gmem_traffic_counts_only_the_in_range_part():
    from aliensilicon.chips import load_chip
    from aliensilicon.cost import estimate

    t = TASKS["w1"]
    k = next(iter(build_submission(gemm_source(128, 128, 64, w1=True)).values()))
    shape = {"M": 64, "N": 64, "K": 32}  # one 128x128x64 tile over a 64x64x32 problem
    r = estimate(k, load_chip("t4-guess"), t.dims(shape) | shape)
    assert r["bytes"]["L2"] == 2 * (64 * 32 + 32 * 64 + 64 * 64)
    assert r["work"]["MMA"] == 2 * 128 * 128 * 64  # but the padded tile is still computed
