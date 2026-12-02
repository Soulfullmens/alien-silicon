# aliensilicon/chips

**Track:** Shared core · **Built:** Week 3 · **Generator:** Phase 2 (Weeks 13–17)

Chip profiles (§10): `schema.json` (JSON Schema v1), the sanity rules JSON Schema cannot express
(`sanity_errors`, §10.3), and the built-in profiles in `profiles/`.

| Profile | Family | What it is |
|---|---|---|
| `t4-guess` | familiar | §10.1 T4 guess from public specs. Replaced by `t4-cal` after Week 10 calibration. |
| `blackwell-like-guess` | familiar | B200-like guess. MMA 8192 flop/clk/SM but MUFU still 16/clk/SM: the FA4 ratio. |
| `balanced-guess` | balanced | Same, with MUFU ×4 and SMEM bandwidth ×2: the time-machine control (FA4 tricks should not help). |

Units: MMA throughput in **flops** per clock per SM (a multiply-add is 2); FMA, MUFU and INT in
**lane-ops** (one element op) per clock per SM; SMEM/TMEM bandwidth per SM; L2/GMEM bandwidth chip-wide.

The chip also sets the interpreter's numerics: `mufu.ulp_error` and `mma.k_chunk` (accumulator
rounding interval). `cost_v1` holds the two overlap parameters the analytical cost model uses until
calibration fits them.

```python
from aliensilicon.chips import load_chip, chip_sha256, numerics
chip = load_chip("t4-guess")          # or load_chip("path/to/chip.json"); always validated
```

CLI: `aliensilicon chips list | show <chip> | validate <chip>`.
