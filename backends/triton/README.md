# backends/triton

Tile IR → Triton, so kernels from agents become real GPU code (NVIDIA; AMD via ROCm Triton).

| | What |
|---|---|
| `lower.py` | `lower(kernel, dims)` for **any** kernel; `run(...)` on a GPU or on CPU with `TRITON_INTERPRET=1` (set before Triton is imported); `ptxas_resources(kernel, dims, arch, max_regs)` registers and spills from NVIDIA's ptxas, no GPU needed |
| `__init__.py` | Hand-written GEMM and softmax families for `analysis/sim2real.py measure` |

CLI: `aliensilicon lower kernel.py --task w3 --out kernel_triton.py` writes a runnable Triton file.

Checked: all 46 kernels we have (3 baselines, 42 family variants, the FlashAttention-style fixture) run correctly after lowering, on non-power-of-two shapes, compared with the float64 reference (`tests/test_lower.py`). With registers and spills from the lowered code, the simulator ranks the 27 GEMM tilings measured on a real T4 with Spearman ρ = 0.94.

Security: the IR comes from untrusted agents. The generator writes only integers, finite floats and names from fixed tables into the source; no name or string from the IR reaches it (`tests/test_lower.py` tries crafted IR).

Not lowerable yet: `gather_load`, multi-kernel programs, views of part of an SMEM/RMEM tile, `mma` tiles smaller than 16.

Finding: Triton 3.9 emits no tensor-core instructions for sm_75 (T4).
