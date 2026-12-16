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
