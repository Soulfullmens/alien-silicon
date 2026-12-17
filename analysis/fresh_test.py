"""A pre-registered test of cost model v2.1 on kernels never measured before (free Colab T4).

    python analysis/fresh_test.py predict        # offline, no GPU: freezes predictions (commit before measuring)
    python analysis/fresh_test.py measure        # on the T4: prints one JSON line to paste back
    python analysis/fresh_test.py score FILE     # offline: scores the frozen predictions against FILE

The sets are new shapes the model was never checked on:
    F1  W1 GEMM family (27 tilings), M = N = K = 1024
    F2  W1 GEMM family (27 tilings), M = 4096, N = 1024, K = 512
    F3  W3 attention family (6) + the online-softmax kernel, seq = 2048
All are lowered by the generic IR -> Triton lowering (the path agent kernels take), not hand-written Triton.

Fixed before any measurement (CRITERIA below, also in docs/decision_log.md 2026-12-17). Scoring is
mechanical: the predicted cycles are turned into ms with the clock measured for each kernel, and the L2 and DRAM
bandwidths measured by the bandwidth microbenchmark in the same run. Nothing else is adjusted.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "analysis" / "results"
PRED = RES / "prediction_fresh_t4.json"
SETS = {"F1": ("w1", {"M": 1024, "N": 1024, "K": 1024}),
        "F2": ("w1", {"M": 4096, "N": 1024, "K": 512}),
        "F3": ("w3", {"seq": 2048})}
CRITERIA = [
    "C1: v2.1 Spearman >= 0.90 on F1 and on F2 separately",
    "C2: v2.1 mean absolute error <= 25% over F1+F2, and below v2's (every spill to DRAM)",
    "C3: F3: v2.1 predicts the online kernel slower than the best family kernel, and mean absolute error <= 20%",
]


def kernels(task_id: str) -> dict:
    from aliensilicon.search import _build, family_sources

    if task_id == "w3":
        from analysis.sim2real import w3_kernels

        return w3_kernels()
    return {n: _build(s) for n, s in family_sources(task_id).items()}


def compulsory(task_id: str, shape: dict) -> int:
    if task_id == "w1":
        return 2 * (shape["M"] * shape["K"] + shape["K"] * shape["N"] + shape["M"] * shape["N"])
    return 2 * 4 * shape["seq"] * 64


def predict() -> None:
    from aliensilicon.chips import load_chip
    from aliensilicon.cost import estimate
    from aliensilicon.cost.v2 import dram_share_of_spills, estimate_compiled
    from aliensilicon.tasks import TASKS
    from backends.triton.lower import counters

    chip = load_chip("t4-triton")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "aliensilicon", "backends"],
                                capture_output=True, text=True, cwd=ROOT).stdout.strip())
    out = {"made_before_measurement": True, "date": "2026-12-17", "git_commit_of_model": commit,
           "model_code_dirty": dirty, "chip": "t4-triton", "criteria": CRITERIA, "sets": {}}
    for set_name, (task_id, shape) in SETS.items():
        task = TASKS[task_id]
        dims = task.dims(shape) | shape
        rows = {}
        for name, k in kernels(task_id).items():
            c = counters(k, dims, arch=75)
            e = estimate_compiled(c, chip)  # only the core (on-SM) cycles are taken from here
            share = dram_share_of_spills(c, chip)
            try:
                v1 = estimate(k, chip, dims)["kernel_cycles"]
            except Exception:  # noqa: BLE001 - v1 may reject a kernel the real GPU runs
                v1 = None
            rows[name] = {"core_cycles": max(e["terms"][t] for t in ("issue", "fma", "smem")),
                          "spill_bytes": c["local_bytes"], "spill_dram_share": share,
                          "compulsory_bytes": compulsory(task_id, shape), "regs": c["regs"],
                          "stack_bytes": c["stack_bytes"], "bottleneck": e["bottleneck"],
                          "bank_conflict_share": e["bank_conflict_share"], "v1_kernel_cycles": v1}
            print(set_name, name, {k2: rows[name][k2] for k2 in ("core_cycles", "spill_bytes", "spill_dram_share")},
                  flush=True)
        out["sets"][set_name] = {"task": task_id, "shape": shape, "kernels": rows}
    PRED.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", PRED)


def measure() -> None:
    from aliensilicon.tasks import TASKS
    from backends.triton.lower import measure as measure_lowered
    from backends.triton.microbench import bandwidth

    out = {"bandwidth": bandwidth(), "sets": {}}
    for set_name, (task_id, shape) in SETS.items():
        r = measure_lowered(kernels(task_id), TASKS[task_id], shape)
        out["device"] = r.get("device")
        out["triton"] = r.get("triton")
        out["sets"][set_name] = {n: {k: v[k] for k in ("ms", "spread", "sm_mhz_mean", "correct", "launched", "error")
                                     if k in v} for n, v in r["results"].items()}
        print(set_name, "done", file=sys.stderr, flush=True)
    print(json.dumps(out, separators=(",", ":")))


def _ms(p: dict, mhz: float, l2_bpc: float, dram_gbs: float, rule: str) -> float:
    share = p["spill_dram_share"] if rule == "cache" else 1.0
    f = mhz * 1e6
    return 1e3 * (p["core_cycles"] / f + p["spill_bytes"] * (1 - share) / (l2_bpc * f)
                  + (p["spill_bytes"] * share + p["compulsory_bytes"]) / (dram_gbs * 1e9))


def score(path: Path) -> None:
    from analysis.sim2real import spearman

    pred = json.loads(PRED.read_text())
    real = json.loads(path.read_text())
    bw = real["bandwidth"]
    l2_bpc, dram_gbs = bw["l2"]["bytes_per_clk"], bw["dram"]["gb_s"]
    print(f"measured L2 {l2_bpc:.0f} B/clk, DRAM {dram_gbs:.0f} GB/s;",
          f"predictions from commit {pred['git_commit_of_model']}")
    report = {}
    for set_name, s in pred["sets"].items():
        meas = {n: v for n, v in real["sets"][set_name].items() if "ms" in v and v.get("correct")}
        names = sorted(meas)
        r = [meas[n]["ms"] for n in names]
        row = {"n": len(names)}
        for rule, label in (("cache", "v2.1"), ("dram", "v2")):
            # each kernel's measured clock; 1590 MHz (the T4's steady clock in every run) if nvidia-smi gave none
            mhz = [sum(m) / len(m) if (m := meas[n].get("sm_mhz_mean")) else 1590 for n in names]
            p = [_ms(s["kernels"][n], f, l2_bpc, dram_gbs, rule) for n, f in zip(names, mhz, strict=True)]
            err = [abs(a / b - 1) for a, b in zip(p, r, strict=True)]
            row[label] = {"spearman": spearman(p, r), "mae": sum(err) / len(err)}
            row[label + "_ms"] = dict(zip(names, p, strict=True))
        v1 = [s["kernels"][n]["v1_kernel_cycles"] for n in names]
        if None not in v1:
            row["v1_spearman"] = spearman(v1, r)
        row["real_ms"] = dict(zip(names, r, strict=True))
        report[set_name] = row
        print(set_name, {k: v for k, v in row.items() if not k.endswith("_ms")})
    f12 = [(report[s]["v2.1_ms"][n], report[s]["real_ms"][n], report[s]["v2_ms"][n]) for s in ("F1", "F2")
           for n in report[s]["real_ms"]]
    mae21 = sum(abs(p / r - 1) for p, r, _ in f12) / len(f12)
    mae2 = sum(abs(q / r - 1) for _, r, q in f12) / len(f12)
    f3 = report["F3"]
    best_family = min(v for n, v in f3["v2.1_ms"].items() if n != "online")
    verdict = {
        CRITERIA[0]: report["F1"]["v2.1"]["spearman"] >= 0.9 and report["F2"]["v2.1"]["spearman"] >= 0.9,
        CRITERIA[1]: mae21 <= 0.25 and mae21 < mae2,
        CRITERIA[2]: f3["v2.1_ms"].get("online", 0) > best_family and f3["v2.1"]["mae"] <= 0.20,
    }
    for c, ok in verdict.items():
        print("PASS" if ok else "FAIL", c)
    print(f"F1+F2 mean abs error: v2.1 {mae21:.1%}, v2 {mae2:.1%}")
    (RES / "fresh_t4_score.json").write_text(json.dumps({"verdict": verdict, "mae_f12": {"v2.1": mae21, "v2": mae2},
                                                         "report": report}, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("predict")
    sub.add_parser("measure")
    sc = sub.add_parser("score")
    sc.add_argument("real", type=Path)
    a = ap.parse_args()
    {"predict": predict, "measure": measure}.get(a.cmd, lambda: score(a.real))()
