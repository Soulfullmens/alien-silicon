# aliensilicon/search

Ground-truth search (§16): one kernel family per task, every variant a valid submission (`tests/test_search.py`).

| Task | Family | Variants |
|---|---|---|
| W1 GEMM | BM × BN output tile, BK step, SMEM staging, clipped edges | 27 |
| W2 softmax | rows per CTA × threads, row in registers | 9 |
| W3 attention | three-pass streaming, query block × key/value block | 6 |

`task_optimum(task, chip)` gives the family's best on a chip. It is the optimum of the family, not of all programs: the families contain no online softmax and no fusion, so beating them (`frac_opt` > 1.02) is a candidate discovery.
