"""Pre-registered test of cost model v2.2 (the L1 spill rule) on kernels never measured before (free Colab T4).

    python analysis/fresh_test2.py predict       # offline, no GPU: freezes predictions (commit before measuring)
    python analysis/fresh_test2.py measure       # on the T4: prints one JSON line to paste back
    python analysis/fresh_test2.py score FILE    # offline: scores the frozen predictions against FILE

Why: on the pilot agent run v2.1 predicted the W1 baseline 36% too fast, so it understated every GEMM speedup
(1.83x predicted, 2.80x measured). v2.2 keeps spills that fit in the free L1 out of L2, and charges L2 at a
fixed 573 GB/s (measured on the T4) instead of a per-clock rate. It was designed on the pilot, F1 and F2 data, so
only new shapes can test it:
    G1  W1 baseline + 27 tilings, M = 2048, N = 512, K = 768
    G2  W1 baseline + 27 tilings, M = 640, N = 1536, K = 384
    G3  W3 baseline + 6 family kernels + online softmax, seq = 1536
Scoring is mechanical: cycles -> ms with each kernel's measured clock; DRAM at the bandwidth measured in the
same run; v2.2's L2 rate is the fixed constant, v2.1's is the run's measured L2 bytes per clock (as in test 1).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "analysis" / "results"
PRED = RES / "prediction_fresh2_t4.json"
SETS = {"G1": ("w1", {"M": 2048, "N": 512, "K": 768}),
        "G2": ("w1", {"M": 640, "N": 1536, "K": 384}),
        "G3": ("w3", {"seq": 1536})}
CRITERIA = [
    "D1: v2.2 Spearman >= 0.95 on G1 and on G2 separately",
    "D2: v2.2 mean absolute error <= 15% over G1+G2, and below v2.1's",
    "D3: on G1 and on G2, v2.2's predicted speedup of the measured-best family kernel over the baseline is "
    "within 20% of the measured speedup",
    "D4: G3: v2.2 mean absolute error <= 15%, and not above v2.1's",
]


def _kernels(task_id: str) -> dict:
    from aliensilicon.search import _build, family_sources
    from aliensilicon.tasks import TASKS

    if task_id == "w3":
        from analysis.sim2real import w3_kernels

        ks = w3_kernels()
    else:
        ks = {n: _build(s) for n, s in family_sources(task_id).items()}
    return {"baseline": _build(TASKS[task_id].baseline_source())} | ks


def compulsory(task_id: str, shape: dict) -> int:
    if task_id == "w1":
        return 2 * (shape["M"] * shape["K"] + shape["K"] * shape["N"] + shape["M"] * shape["N"])
    return 2 * 4 * shape["seq"] * 64


def predict() -> None:
    from aliensilicon.chips import load_chip
    from aliensilicon.cost.v2 import L2_GB_S, dram_share_of_spills, estimate_compiled, spills_fit_l1
    from aliensilicon.tasks import TASKS
    from backends.triton.lower import counters

    chip = load_chip("t4-triton")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "aliensilicon", "backends"],
                                capture_output=True, text=True, cwd=ROOT).stdout.strip())
    out = {"made_before_measurement": True, "date": "2026-12-19", "git_commit_of_model": commit,
           "model_code_dirty": dirty, "chip": "t4-triton", "l2_gb_s": L2_GB_S[75], "criteria": CRITERIA, "sets": {}}
    for set_name, (task_id, shape) in SETS.items():
        task = TASKS[task_id]
        dims = task.dims(shape) | shape
        rows = {}
        for name, k in _kernels(task_id).items():
            c = counters(k, dims, arch=75)
            e = estimate_compiled(c, chip)
            rows[name] = {"core_cycles": max(e["terms"][t] for t in ("issue", "fma", "smem")),
                          "spill_bytes": c["local_bytes"], "spill_dram_share": dram_share_of_spills(c, chip),
                          "spills_fit_l1": bool(c["local_bytes"]) and spills_fit_l1(c, chip),
                          "compulsory_bytes": compulsory(task_id, shape), "regs": c["regs"],
                          "stack_bytes": c["stack_bytes"]}
            print(set_name, name, rows[name], flush=True)
        out["sets"][set_name] = {"task": task_id, "shape": shape, "kernels": rows}
    PRED.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", PRED)


def measure() -> None:
    from aliensilicon.tasks import TASKS
    from backends.triton.lower import measure as measure_lowered
    from backends.triton.microbench import bandwidth

    out = {"bandwidth": bandwidth(), "sets": {}}
    for set_name, (task_id, shape) in SETS.items():
        r = measure_lowered(_kernels(task_id), TASKS[task_id], shape)
        out["device"], out["triton"] = r.get("device"), r.get("triton")
        out["sets"][set_name] = {n: {k: v[k] for k in ("ms", "spread", "sm_mhz_mean", "correct", "launched", "error")
                                     if k in v} for n, v in r["results"].items()}
        print(set_name, "done", file=sys.stderr, flush=True)
    print(json.dumps(out, separators=(",", ":")))


def _ms(p: dict, mhz: float, dram_gbs: float, rule: str, l2_bpc: float, l2_gbs: float) -> float:
    f, share = mhz * 1e6, p["spill_dram_share"]
    spill = 0.0 if rule == "v2.2" and p["spills_fit_l1"] else p["spill_bytes"]
    l2_s = spill * (1 - share) / (l2_gbs * 1e9) if rule == "v2.2" else spill * (1 - share) / (l2_bpc * f)
    return 1e3 * (p["core_cycles"] / f + l2_s + (spill * share + p["compulsory_bytes"]) / (dram_gbs * 1e9))


def score(path: Path) -> dict:
    from analysis.sim2real import spearman

    pred, real = json.loads(PRED.read_text()), json.loads(path.read_text())
    l2_bpc, dram_gbs = real["bandwidth"]["l2"]["bytes_per_clk"], real["bandwidth"]["dram"]["gb_s"]
    print(f"DRAM {dram_gbs:.0f} GB/s, v2.1 L2 {l2_bpc:.0f} B/clk, v2.2 L2 {pred['l2_gb_s']} GB/s;",
          f"predictions from commit {pred['git_commit_of_model']}")
    rep = {}
    for set_name, s in pred["sets"].items():
        meas = {n: v for n, v in real["sets"][set_name].items() if "ms" in v and v.get("correct")}
        names = sorted(meas)
        r = [meas[n]["ms"] for n in names]
        mhz = [sum(m) / len(m) if (m := meas[n].get("sm_mhz_mean")) else 1590 for n in names]
        row = {"n": len(names), "real_ms": dict(zip(names, r, strict=True))}
        for rule in ("v2.2", "v2.1"):
            p = [_ms(s["kernels"][n], f, dram_gbs, rule, l2_bpc, pred["l2_gb_s"]) for n, f in zip(names, mhz,
                                                                                               strict=True)]
            row[rule] = {"spearman": spearman(p, r), "mae": sum(abs(a / b - 1) for a, b in zip(p, r, strict=True))
                         / len(r), "ms": dict(zip(names, p, strict=True))}
        fam = [n for n in names if n != "baseline" and n != "online"]
        best = min(fam, key=lambda n: row["real_ms"][n])
        row["speedup_best_family"] = {"kernel": best, "real": row["real_ms"]["baseline"] / row["real_ms"][best],
                                      **{k: row[k]["ms"]["baseline"] / row[k]["ms"][best] for k in ("v2.2", "v2.1")}}
        rep[set_name] = row
        print(set_name, {k: round(row[k]["spearman"], 3) for k in ("v2.2", "v2.1")},
              {k: round(row[k]["mae"], 3) for k in ("v2.2", "v2.1")}, row["speedup_best_family"])
    g12 = [(rep[s]["v2.2"]["ms"][n], rep[s]["v2.1"]["ms"][n], rep[s]["real_ms"][n]) for s in ("G1", "G2")
           for n in rep[s]["real_ms"]]
    mae22, mae21 = (sum(abs(t[i] / t[2] - 1) for t in g12) / len(g12) for i in (0, 1))
    sp = {s: abs(rep[s]["speedup_best_family"]["v2.2"] / rep[s]["speedup_best_family"]["real"] - 1)
          for s in ("G1", "G2")}
    verdict = {CRITERIA[0]: all(rep[s]["v2.2"]["spearman"] >= 0.95 for s in ("G1", "G2")),
               CRITERIA[1]: mae22 <= 0.15 and mae22 < mae21,
               CRITERIA[2]: all(v <= 0.20 for v in sp.values()),
               CRITERIA[3]: rep["G3"]["v2.2"]["mae"] <= 0.15 and rep["G3"]["v2.2"]["mae"] <= rep["G3"]["v2.1"]["mae"]}
    for c, ok in verdict.items():
        print("PASS" if ok else "FAIL", c)
    print(f"G1+G2 mean abs error: v2.2 {mae22:.1%}, v2.1 {mae21:.1%}; speedup error {sp}")
    out = {"verdict": verdict, "mae_g12": {"v2.2": mae22, "v2.1": mae21}, "speedup_error": sp, "report": rep}
    (RES / "fresh2_t4_score.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("predict")
    sub.add_parser("measure")
    sub.add_parser("score").add_argument("real", type=Path)
    a = ap.parse_args()
    {"predict": predict, "measure": measure}.get(a.cmd, lambda: score(a.real))()
