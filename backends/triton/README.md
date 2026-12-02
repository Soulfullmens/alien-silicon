# backends/triton

Tile IR GEMM family → Triton, for real GPUs (NVIDIA sm_80+; AMD via ROCm Triton). `compile_report` compiles for a target with the real Triton toolchain, no GPU needed; `measure` times and checks every variant on a GPU. Used by `analysis/sim2real.py`.

Finding: Triton 3.9 emits no tensor-core instructions for sm_75 (T4).
