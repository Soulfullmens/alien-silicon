# W3, single pass with online softmax (the FlashAttention idea), written in the Tile IR DSL.
# Test fixture only: proves the benchmark can express, verify and reward a discovery beyond the search
# family. Never shown to agents (they see the task prompt, not this repository).
from aliensilicon.ir import (
    GMEM,
    RMEM,
    SMEM,
    add,
    alloc,
    barrier,
    convert,
    f16,
    f32,
    iadd,
    imul,
    kernel,
    load,
    max,
    mma,
    mufu,
    mul,
    program_id,
    reduce,
    serial,
    store,
    sub,
)


@kernel(grid=("q_blocks",), threads=128)
def attention_online(Q: GMEM[f16, ("seq", 64)], K: GMEM[f16, ("seq", 64)], V: GMEM[f16, ("seq", 64)],
                     O: GMEM[f16, ("seq", 64)]):
    r0 = imul(program_id(0), 16)
    r1 = iadd(r0, 16)
    q = alloc(SMEM, (16, 64), f16)
    kb = alloc(SMEM, (64, 64), f16)
    vb = alloc(SMEM, (64, 64), f16)
    load(Q[r0:r1, :], q)
    m = alloc(RMEM, (16, 1), f32, init=-3.0e38)  # running row max
    l = alloc(RMEM, (16, 1), f32, init=0.0)  # running row sum of exp, in units of the current max
    o = alloc(RMEM, (16, 64), f32, init=0.0)  # running unnormalized output
    for j in serial("k_blocks"):
        c0 = imul(j, 64)
        c1 = iadd(c0, 64)
        load(K[c0:c1, :], kb)
        load(V[c0:c1, :], vb)
        barrier()
        s = alloc(RMEM, (16, 64), f32, init=0.0)
        mma(q, kb, s, transpose_b=True)
        m_new = max(m, reduce("max", s, axis=1, scope="cta", keepdims=True))
        alpha = mufu("exp2", mul(sub(m, m_new), 0.18033688011112042))  # rescale what came before
        p = mufu("exp2", mul(sub(s, m_new), 0.18033688011112042))
        load(add(mul(l, alpha), reduce("sum", p, axis=1, scope="cta", keepdims=True)), l)
        load(mul(o, alpha), o)
        mma(convert(p, f16), vb, o)
        load(m_new, m)
        barrier()
    store(convert(mul(o, mufu("rcp", l)), f16), O[r0:r1, :])
