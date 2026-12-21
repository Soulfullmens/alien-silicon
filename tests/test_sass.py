"""Static SASS analysis (backends/triton/sass.py) and cost model v2, checked against hand-made SASS and against
Nsight Compute counters measured on a real T4 (analysis/results/ncu_t4_w3_run5.json)."""
import json
from pathlib import Path

import pytest

from aliensilicon.chips import load_chip
from aliensilicon.cost.v2 import estimate_compiled
from backends.triton.sass import _lop3, analyze, wavefronts

RESULTS = Path(__file__).resolve().parent.parent / "analysis" / "results"


def test_wavefronts_follow_the_bank_rule():
    assert wavefronts([4 * i for i in range(32)], 4) == 1  # one word per bank
    assert wavefronts([0] * 32, 4) == 1  # broadcast
    assert wavefronts([128 * i for i in range(32)], 4) == 32  # every lane in bank 0, different words
    assert wavefronts([256 * (i % 2) for i in range(32)], 4) == 2  # two distinct words in one bank
    assert wavefronts([16 * i for i in range(32)], 16) == 4  # 128-bit: four conflict-free quarter-warp phases
    assert wavefronts([512 * i for i in range(32)], 16) == 32  # 8 lanes per phase all on banks 0-3
    assert wavefronts([8 * i for i in range(32)], 8) == 2


def test_lop3_truth_tables():
    assert _lop3(0b1100, 0b1010, 0, 0xC0) == 0b1000  # a & b
    assert _lop3(0b1100, 0b1010, 0, 0xFC) == 0b1110  # a | b
    assert _lop3(0b1100, 0b1010, 0, 0x3C) == 0b0110  # a ^ b


SASS = """
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   SHF.L.U32 R2, R0, 0x7, RZ ;
        /*0020*/                   LOP3.LUT R3, R0, 0x1f, RZ, 0xc0, !PT ;
        /*0030*/                   SHF.L.U32 R3, R3, 0x2, RZ ;
        /*0040*/                   LDS R4, [R2] ;
        /*0050*/                   LDS R5, [R3+0x80] ;
        /*0060*/                   STL [R1+0x8], R4 ;
        /*0070*/               @P0 BRA 0x40 ;
        /*0080*/                   EXIT ;
        /*0090*/                   BRA 0x90;
"""


def test_analyze_counts_conflicts_spills_and_loop_trips():
    a = analyze(SASS, trips=[10], warps=2)
    # per warp and iteration: a 32-way conflict (stride 128 B) and a conflict-free load
    assert a["smem_wavefronts"] == 2 * 10 * (32 + 1)
    assert a["smem_ideal"] == 2 * 10 * 2
    assert a["local_bytes"] == 2 * 10 * 4 * 32
    assert a["inst"]["LDS"] == 2 * 10 * 2 and a["inst"]["S2R"] == 2
    with pytest.raises(ValueError):
        analyze(SASS, trips=[10, 3], warps=1)


def test_estimate_compiled_terms():
    chip = load_chip("t4-triton")
    c = {"inst": {"FFMA": 40 * 1000}, "inst_total": 40 * 1000, "smem_wavefronts": 40 * 1000, "smem_ideal": 40 * 500,
         "local_bytes": 0}
    e = estimate_compiled(c, chip)
    assert e["terms"]["fma"] == 500 and e["terms"]["smem"] == 2000 and e["terms"]["issue"] == 250
    assert e["bottleneck"] == "smem" and e["bank_conflict_share"] == 0.5
    spill = estimate_compiled(c | {"local_bytes": 1e9}, chip)
    assert spill["bottleneck"] == "dram"
    # DRAM is fixed in bytes per second: at half the clock it costs half the cycles
    assert estimate_compiled(c | {"local_bytes": 1e9}, chip, clock_ghz=chip["clock_ghz"] / 2)["terms"]["dram"] == \
        pytest.approx(spill["terms"]["dram"] / 2)


@pytest.mark.parametrize("name", ["q16_k32", "online"])
def test_counters_match_nsight_compute_on_a_t4(name):
    """Offline compile + static SASS analysis reproduce what Nsight Compute counted on the T4: the kernel that
    ran (64 registers for `online`), its instructions and spill bytes exactly, its shared wavefronts within 15%."""
    pytest.importorskip("triton")
    from aliensilicon.tasks import TASKS
    from analysis.sim2real import W3_SHAPE, w3_kernels
    from backends.triton.lower import counters, ptxas_resources

    run5 = json.loads((RESULTS / "ncu_t4_w3_run5.json").read_text())
    col = {c: i for i, c in enumerate(run5["columns"])}
    real = run5["kernels"][name]
    dims = TASKS["w3"].dims(W3_SHAPE) | W3_SHAPE
    k = w3_kernels()[name]
    assert ptxas_resources(k, dims, arch=75)["regs"] == real[col["regs"]]
    c = counters(k, dims, arch=75)
    assert c["inst_total"] == pytest.approx(real[col["inst_executed"]], rel=0.01)
    assert c["local_bytes"] == pytest.approx(real[col["local_ld_bytes"]] + real[col["local_st_bytes"]], rel=0.01)
    assert c["smem_wavefronts"] == pytest.approx(real[col["smem_wavefronts"]], rel=0.15)


def test_spill_rule_keeps_small_footprints_in_l2():
    from aliensilicon.cost.v2 import dram_share_of_spills, resident_ctas

    chip = load_chip("t4-triton")
    base = {"inst": {}, "inst_total": 0, "smem_wavefronts": 0, "smem_ideal": 0, "local_bytes": 1e9,
            "threads_per_cta": 128, "regs": 255, "smem_bytes": 16384, "ctas": 1024}
    assert resident_ctas(base, chip) == 2  # 255 regs x 128 threads: two CTAs fill the register file
    small = base | {"stack_bytes": 200}  # 200 B x 256 threads x 40 SMs = 2 MB < 4 MB L2
    big = base | {"stack_bytes": 4000}  # 41 MB
    assert dram_share_of_spills(small, chip) == 0.0
    assert dram_share_of_spills(big, chip) == pytest.approx(1 - chip["l2_bytes"] / (4000 * 256 * 40))
    e_small, e_big = estimate_compiled(small, chip, spill_rule="cache"), estimate_compiled(big, chip)
    assert e_small["terms"]["dram"] == 0 and e_small["terms"]["l2"] > 0  # v2.1 behaviour kept
    assert e_big["terms"]["dram"] > e_small["terms"]["dram"]
    assert estimate_compiled(small, chip, spill_rule="dram")["terms"]["l2"] == 0  # v2 behaviour kept


def test_v22_keeps_spills_that_fit_in_free_l1_out_of_l2():
    from aliensilicon.cost.v2 import estimate_compiled, l1_free_bytes

    chip = load_chip("t4-triton")
    base = {"inst_total": 1000, "inst": {}, "smem_wavefronts": 0, "smem_ideal": 0, "local_bytes": 10**8,
            "threads_per_cta": 128, "regs": 255, "smem_bytes": 16384, "ctas": 1024}
    assert l1_free_bytes(base, chip) == 65536  # 2 CTAs x 16 KB shared -> 32 KB carve-out of 96 KB
    fits = estimate_compiled(base | {"stack_bytes": 200}, chip)  # 200 B x 256 threads = 50 KB
    spills = estimate_compiled(base | {"stack_bytes": 300}, chip, clock_ghz=1.59)  # 75 KB
    assert fits["spills_in_l1"] and fits["terms"]["l2"] == fits["terms"]["dram"] == 0
    assert spills["terms"]["l2"] == pytest.approx(10**8 / (573 / 1.59))  # fixed 573 GB/s at 1.59 GHz
    assert estimate_compiled(base | {"stack_bytes": 300}, chip, clock_ghz=0.795)["terms"]["l2"] == \
        pytest.approx(spills["terms"]["l2"] / 2)  # per-clock cost halves at half the clock


def test_bandwidth_microbenchmark_compiles_for_the_t4():
    pytest.importorskip("triton")
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from backends.triton.microbench import stream_read

    sig = {"X": "*fp16", "OUT": "*fp32", "n": "i32", "REPS": "constexpr", "BLOCK": "constexpr"}
    k = triton.compile(ASTSource(stream_read, sig, constexprs={"REPS": 2, "BLOCK": 1024}),
                       target=GPUTarget("cuda", 75, 32), options={"num_warps": 4})
    assert "ld.global.cg" in k.asm["ptx"]  # bypasses L1, so the 3 MB buffer measures L2


def test_v23_spreads_on_sm_work_over_busy_sms_only():
    chip = load_chip("t4-triton")
    c = {"inst_total": 4_000_000, "inst": {}, "smem_wavefronts": 0, "smem_ideal": 0, "local_bytes": 0,
         "stack_bytes": 0, "threads_per_cta": 128, "regs": 128, "smem_bytes": 0}
    full, small = estimate_compiled(c | {"ctas": 80}, chip), estimate_compiled(c | {"ctas": 16}, chip)
    assert small["terms"]["issue"] == pytest.approx(full["terms"]["issue"] * 40 / 16)  # 16 of 40 SMs busy
