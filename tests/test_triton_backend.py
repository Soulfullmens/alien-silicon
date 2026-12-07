"""The real-hardware path is checked with the real Triton compiler (no GPU needed)."""
import pytest

pytest.importorskip("triton")

from aliensilicon.chips import load_chip  # noqa: E402
from aliensilicon.cost import check_fits  # noqa: E402
from aliensilicon.search import GEMM_TILES, gemm_dims, gemm_variant  # noqa: E402
from backends.triton import compile_report  # noqa: E402


def test_smem_model_matches_the_triton_compiler():
    chip = load_chip("blackwell-like-guess")
    for t in GEMM_TILES:
        ours = check_fits(gemm_variant(*t), chip, gemm_dims({"M": 512, "N": 512, "K": 512}, *t))["smem"]
        assert compile_report(*t, arch=80)["smem_bytes"] == ours, t


def test_tensor_cores_on_sm80_but_not_on_t4():
    """Known Triton limit: tl.dot lowers to scalar FMAs on sm_75. If this changes, re-anchor the T4."""
    assert compile_report(64, 64, 32, arch=80)["mma_sync"] > 0
    t4 = compile_report(64, 64, 32, arch=75)
    assert t4["mma_sync"] == 0 and t4["fma_f32"] > 0


def test_spearman():
    from analysis.sim2real import spearman

    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_t4_triton_profile_matches_what_triton_does_on_sm75():
    """No tensor cores through Triton on a T4, so the profile must put GEMM on the FMA pipe."""
    from aliensilicon.cost import estimate

    dims = gemm_dims({"M": 512, "N": 512, "K": 512}, 64, 64, 32)
    r = estimate(gemm_variant(64, 64, 32), load_chip("t4-triton"), dims)
    assert "mma_fallback" in r["flags"] and "MMA" not in r["work"]


def test_reduce_model_matches_the_shuffles_triton_emits():
    """Per-warp shuffle count of one row reduction, for every W2 family variant, equals what the Triton
    compiler generates (two reductions per softmax: max and sum)."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from aliensilicon.cost import reduce_structure
    from aliensilicon.search import W2_VARIANTS
    from backends.triton import softmax_kernel

    sig = {"X": "*fp16", "Y": "*fp16", "rows": "i32", "cols": "i32", "R": "constexpr", "BLOCK": "constexpr"}
    for r, t in W2_VARIANTS:
        k = triton.compile(ASTSource(softmax_kernel, sig, constexprs={"R": r, "BLOCK": 2048}),
                           target=GPUTarget("cuda", 75, 32), options={"num_warps": t // 32})
        shuffles, cross_warp = reduce_structure((r, 2048), 1, t, 32)
        assert k.asm["ptx"].count("shfl.sync") == 2 * shuffles // (t // 32), (r, t)
        assert cross_warp


def test_gpu_clock_summary():
    from backends.triton.gpuclock import _summarize, sampled

    rec = {}
    with sampled(rec):
        pass
    assert "sm_mhz" in rec  # None without a GPU, never an exception
    s = _summarize([["480", "5000", "35.1", "61", "0x4"], ["1590", "5000", "69.9", "70", "0x0"], ["N/A"] * 5])
    assert s["sm_mhz"] == {"mean": 1035.0, "min": 480.0, "max": 1590.0}
    assert s["throttle_reasons"] == ["0x0", "0x4", "N/A"]
