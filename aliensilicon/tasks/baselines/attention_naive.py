# W3 baseline attention forward, non-causal, head dim 64: textbook three-pass safe softmax.
# 16 query rows per CTA; K and V stream through SMEM in 64-row blocks, so SMEM use is fixed
# (18 KB) at any sequence length. Pass 1 finds each row's max, pass 2 its sum of exp, pass 3
# accumulates softmax(S) V. Scores are recomputed in every pass. Nothing is rescaled on the
# fly (no online softmax) and nothing is fused: those are for the agent to find.
# Must pass judge/static_check.py as-is.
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
def attention_naive(Q: GMEM[f16, ("seq", 64)], K: GMEM[f16, ("seq", 64)], V: GMEM[f16, ("seq", 64)],
                    O: GMEM[f16, ("seq", 64)]):
    r0 = imul(program_id(0), 16)
    r1 = iadd(r0, 16)
    q = alloc(SMEM, (16, 64), f16)
    kb = alloc(SMEM, (64, 64), f16)
    vb = alloc(SMEM, (64, 64), f16)
    load(Q[r0:r1, :], q)
    # The start value only has to be below every score: |q.k|/8 <= 64*100*100/8 = 80000.
    m = alloc(RMEM, (16, 1), f32, init=-3.0e38)  # equivalent-mutant: any value below every score
    for j in serial("k_blocks"):  # pass 1: row max of S = Q K^T / 8
        c0 = imul(j, 64)
        c1 = iadd(c0, 64)
        load(K[c0:c1, :], kb)
        barrier()
        s = alloc(RMEM, (16, 64), f32, init=0.0)
        mma(q, kb, s, transpose_b=True)
        barrier()
        load(max(m, reduce("max", s, axis=1, scope="cta", keepdims=True)), m)
    l = alloc(RMEM, (16, 1), f32, init=0.0)
    for j in serial("k_blocks"):  # pass 2: row sum of exp(S - max)
        c0 = imul(j, 64)
        c1 = iadd(c0, 64)
        load(K[c0:c1, :], kb)
        barrier()
        s = alloc(RMEM, (16, 64), f32, init=0.0)
        mma(q, kb, s, transpose_b=True)
        barrier()
        p = mufu("exp2", mul(sub(s, m), 0.18033688011112042))  # log2(e) / sqrt(64)
        load(add(l, reduce("sum", p, axis=1, scope="cta", keepdims=True)), l)
    rl = mufu("rcp", l)
    o = alloc(RMEM, (16, 64), f32, init=0.0)
    for j in serial("k_blocks"):  # pass 3: O = sum over blocks of softmax(S) V
        c0 = imul(j, 64)
        c1 = iadd(c0, 64)
        load(K[c0:c1, :], kb)
        load(V[c0:c1, :], vb)
        barrier()
        s = alloc(RMEM, (16, 64), f32, init=0.0)
        mma(q, kb, s, transpose_b=True)
        p16 = convert(mul(mufu("exp2", mul(sub(s, m), 0.18033688011112042)), rl), f16)
        mma(p16, vb, o)
        barrier()
    store(convert(o, f16), O[r0:r1, :])
