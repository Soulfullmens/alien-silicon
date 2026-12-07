"""Record the GPU's real SM clock, power and throttle state while a measurement runs.

Free cloud GPUs often run far below their rated clock (a Colab T4 measured ~0.47 GHz, rated 1.59 GHz
boost), so converting measured time to cycles needs the clock *during* the run, not the spec sheet.
Samples `nvidia-smi` every 20 ms in a background process; returns None fields where it is unavailable.
"""
import shutil
import subprocess
from contextlib import contextmanager
from typing import Any

FIELDS = ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "clocks_throttle_reasons.active")


@contextmanager
def sampled(record: dict[str, Any]):
    """with sampled(rec): run_kernels()  ->  rec gets sm_mhz {mean, min, max}, power_w, temp_c, throttle."""
    exe = shutil.which("nvidia-smi")
    proc = None
    if exe:
        proc = subprocess.Popen([exe, f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits",
                                 "-lms", "20"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        yield record
    finally:
        rows = []
        if proc:
            proc.terminate()
            out, _ = proc.communicate(timeout=10)
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == len(FIELDS):
                    rows.append(parts)
        record.update(_summarize(rows))


def _summarize(rows: list[list[str]]) -> dict[str, Any]:
    def nums(i: int) -> list[float]:
        out = []
        for r in rows:
            try:
                out.append(float(r[i]))
            except ValueError:
                pass
        return out

    sm, power, temp = nums(0), nums(2), nums(3)
    return {"clock_samples": len(rows),
            "sm_mhz": {"mean": sum(sm) / len(sm), "min": min(sm), "max": max(sm)} if sm else None,
            "power_w_max": max(power) if power else None, "temp_c_max": max(temp) if temp else None,
            "throttle_reasons": sorted({r[4] for r in rows}) if rows else None}


def warm_up(seconds: float = 3.0) -> dict[str, Any]:
    """Keep the GPU busy until it leaves its idle clock (a Colab T4 starts at 300 MHz and ramps to 1590 MHz).
    The first kernel of a run used to be timed during the ramp and looked 2x slower than it is."""
    import time

    import torch

    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    rec: dict[str, Any] = {}
    with sampled(rec):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            for _ in range(8):
                a = (a @ a).clamp_(-1, 1)
            torch.cuda.synchronize()
    return rec


def steady(clock: dict[str, Any], tolerance: float = 0.9) -> bool | None:
    """True if the SM clock stayed within `tolerance` of its maximum while timing; None without data."""
    sm = clock.get("sm_mhz")
    return None if not sm else sm["min"] >= tolerance * sm["max"]
