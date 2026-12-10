# SPDX-License-Identifier: MIT
"""Fused shared experts of MegaMoEInternode (rank-local, no communication).

``forward(..., fused_shared_experts=N)`` adds N shared experts to the routed
output: out[t] = bf16(sum_routed_parts_f32[t] + sum_j sh_out[j][t]), with
sh_out[j][t] = bf16(w[t, j] * (act(x[t] W1_j) W2_j)) computed by this rank on
its own rows. The shared experts are outside the routing and the cross-rank
layout: nothing here touches the window, the rail or a peer.

Work units (one CTA each, 8 waves), claimed from one rank-local counter:

* GEMM1 unit (j, n-block, m-tile): ``_gemm1_body_m16`` on 32 input rows read
  straight from the rail records (A = MX x, row stride REC_BYTES) against
  W1_j's 256 gate/up columns; the activation and its requantization are the
  routed GEMM1's epilogue (a8w4: BF16 then MXFP8, a4w4: MXFP4). h1 goes to
  ``sh_h1`` write-through (SC0|SC1). Units are n-block major within an expert
  so concurrent CTAs share W1 columns.
* GEMM2 unit (j, n-block pair, m-tile): ``gemm2_compute_pipe`` on that m-tile's
  h1 (A loads with SC1, device scope) against W2_j; each row is weighted by
  w[t, j] and stored BF16 write-through into ``sh_out[j]``.

All GEMM1 units come before all GEMM2 units in claim order, so a GEMM2 unit
only waits for GEMM1 units that are already claimed by running CTAs, and a
shared unit never waits for anything outside the shared experts: no cycle
with the routed protocol.

Synchronization (same rank, ISA-level): every data store is SC0|SC1
(write-through past L2) and is drained by ``s_waitcnt vmcnt(0)`` in every wave
before the CTA barrier that precedes thread 0's agent-scope count atomic
(release). Readers poll the generation-tagged ready word with a system-scope
monotonic load and read the data with SC1 loads (device scope: they miss L1
and do not hit a stale L2 line), so no buffer_inv / buffer_wbl2 is needed.
Counters each sit on their own 128-byte line; the last arriver rewinds its
counter to 0 and publishes the generation. The claim head is reset by the
claimant that takes the last value (``units + participants - 1``): every
participating CTA claims until it gets a value past the units, exactly once,
so that claim is the last increment of the launch. Ready words carry the
generation, so graph replays and interleaved N=0 calls (which never touch
these buffers) see no stale state.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, ktrace, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops

from ..mxfp4_gemm_common import k_tiles_total_for, lds_typed_ptr, lds_vec_load
from . import communication as comm2
from .gemm import _bm_constants, _gemm1_body_m16
from .gemm2_pipe import a2_scale_lds_bytes, gemm2_compute_pipe
from .mega_moe_internode_config import select_gemm2_a_look

__all__ = ["SH_BM", "SHARED_MODES", "shared_workspace_layout", "build_shared_experts"]

# Rows of a shared m-tile (GEMM1 and GEMM2).
SH_BM = 32
# GEMM1 tile: K step and N block of the routed GEMM1 (stage1 BK, layout block_n).
_G1_BK = 256
_G1_BN = 256
# "pre": CTAs drain the shared units right after their Stage1 protocol roles,
# before the GEMM1 ready-queue loop (overlaps the rail dispatch). "post": the
# non-QP-owner CTAs drain them in Stage2 part 2 before the combine.
SHARED_MODES = ("pre", "post")
_LINE = 128
# Poll back-off (s_sleep units) of the shared ready words.
_SLEEP = 8
# Write-through stores (pre-gfx12 cache policy): SC0 | SC1.
_WT = 17
# Device-scope loads: SC1.
_SC1 = 16


def _align(v, a):
    return (int(v) + a - 1) // a * a


def shared_workspace_layout(*, n_max: int, mtpr: int, hidden: int, inter: int, a_dtype: str) -> dict:
    """Byte offsets of the rank-private shared-expert workspace (one allocation).

    h1q [n_max, mtpr, inter (fp8) | inter/2 (fp4)], h1s [n_max, mtpr/32 chunks
    in GEMM2's A-scale layout], out [n_max, mtpr, hidden] BF16, then the sync
    words: claim head, GEMM2 done count and the done generation on their own
    lines, the per-(j, m-tile) ready generations, and the per-(j, m-tile)
    GEMM1 counts one line each.
    """
    if mtpr % SH_BM:
        raise ValueError(f"fused shared experts need max_tok_per_rank % {SH_BM} == 0")
    kg2 = inter if a_dtype == "fp8" else inter // 2
    mtiles = mtpr // SH_BM
    lay = {"n_max": int(n_max), "mtpr": int(mtpr), "mtiles": mtiles, "kg2": kg2}
    off = 0
    lay["h1q"], lay["h1q_plane"] = off, mtpr * kg2
    off = _align(off + n_max * mtpr * kg2, 256)
    lay["h1s"], lay["h1s_plane"] = off, mtpr * (inter // 32)
    off = _align(off + n_max * mtpr * (inter // 32), 256)
    lay["out"], lay["out_plane"] = off, mtpr * hidden * 2
    off = _align(off + n_max * mtpr * hidden * 2, 256)
    lay["sync"] = off
    lay["head"] = off
    lay["g2cnt"] = off + _LINE
    lay["done"] = off + 2 * _LINE
    lay["ready"] = off + 3 * _LINE
    off = _align(lay["ready"] + n_max * mtiles * 4, _LINE)
    lay["g1cnt"] = off
    off += n_max * mtiles * _LINE
    lay["sync_bytes"] = off - lay["sync"]
    lay["bytes"] = _align(off, 256)
    return lay


def build_shared_experts(*, n: int, mode: str, participants: int, layout: dict, hidden: int,
                         inter: int, a_dtype: str, rec_bytes: int, g2_bn: int, act: str,
                         swiglu_limit, situ_beta: float, situ_linear_beta: float):
    """Device hooks for ``n`` shared experts; see the module docstring.

    Returns ``SimpleNamespace(lds_bytes, drain, combine_wait, combine_loads)``:
    ``drain(lds_ptr, gen, args)`` runs on every thread of each of the
    ``participants`` CTAs (exactly once per CTA and launch);
    ``combine_wait(gen, args)`` on thread 0 of a combine CTA before its
    barrier; ``combine_loads(token, col, args)`` returns the N i32x4 (8 BF16)
    loads of sh_out[j][token][col:col+8] (zero past the call's rows).
    ``args`` holds the runtime values (records, weights, workspace, tokens).
    """
    n, participants = int(n), int(participants)
    if not 1 <= n <= int(layout["n_max"]):
        raise ValueError(f"fused_shared_experts must be in [1, {layout['n_max']}], got {n}")
    if mode not in SHARED_MODES:
        raise ValueError(f"shared mode must be one of {SHARED_MODES}, got {mode!r}")
    if participants <= 0:
        raise ValueError("shared experts need participating CTAs")
    is_f8 = a_dtype == "fp8"
    n_max, mtiles_max = int(layout["n_max"]), int(layout["mtiles"])
    nb1 = (2 * inter) // _G1_BN  # GEMM1 n-blocks
    g2_bn = int(g2_bn)
    if hidden % (2 * g2_bn):
        raise ValueError(f"hidden {hidden} must hold whole GEMM2 n-block pairs of {g2_bn}")
    np2 = hidden // g2_bn // 2  # GEMM2 n-block pairs (one CTA unit each)
    # LDS: the larger of the two bodies, then the claim mailbox word.
    kh_g1 = _G1_BK if is_f8 else _G1_BK // 2
    g1_lds = _bm_constants(SH_BM, _G1_BN, kh_g1, k_tiles_total_for(hidden, _G1_BK))[3]
    kh_g2 = 256 if is_f8 else 128
    g2_as_off = 3 * SH_BM * kh_g2
    g2_lds = max(2 * SH_BM * g2_bn * 4, g2_as_off + a2_scale_lds_bytes(SH_BM, inter, 8))
    mbox_off = _align(max(g1_lds, g2_lds), 16)
    lds_bytes = mbox_off + 16
    a_look = select_gemm2_a_look(SH_BM)
    swiglu_limit = None if swiglu_limit in (None, 0, 0.0) else float(swiglu_limit)
    L = layout

    def _ws(args, name):
        return fx.Int64(args.ws) + fx.Int64(int(L[name]))

    @flyc.jit
    def _g1_unit(lds_ptr, gen32, u, mt_n, args, lane, wave, tx):
        g1_n = mt_n * fx.Int32(nb1)
        j = u // g1_n
        r = u - j * g1_n
        nb = r // mt_n
        mt = r - nb * mt_n
        ktrace.range_push("S1 shared g1", u)
        _gemm1_body_m16(
            lds_ptr, args.rec_q, args.rec_s, args.w1, args.w1s, fx.Int64(0), None,
            _ws(args, "h1q") + fx.Int64(j) * fx.Int64(int(L["h1q_plane"])),
            _ws(args, "h1s") + fx.Int64(j) * fx.Int64(int(L["h1s_plane"])),
            mt * fx.Int32(nb1) + nb, lane, wave, args.tokens,
            BM=SH_BM, BN=_G1_BN, BK=_G1_BK, K=hidden, N_OUT=2 * inter, NE=n_max,
            act=act, swiglu_limit=swiglu_limit, situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta, h1_wt=True, a_dtype=a_dtype,
            lane_remat=is_f8, a_row_bytes=rec_bytes, as_row_dw=rec_bytes // 4, expert=j)
        # Release: every wave's write-through h1 stores retire, then one count.
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        if tx == fx.Int32(0):
            slot = j * fx.Int32(mtiles_max) + mt
            cnt = _ws(args, "g1cnt") + fx.Int64(slot) * fx.Int64(_LINE)
            old = comm2.atomic_add_agent_deferred(cnt, fx.Int32(1))
            if old == fx.Int32(nb1 - 1):
                # Last GEMM1 unit of (j, m-tile): rewind, then publish.
                comm2.store_i32_global_system_relaxed(cnt, fx.Int32(0))
                comm2.store_i32_global_system_relaxed(
                    _ws(args, "ready") + fx.Int64(slot) * fx.Int64(4), gen32)
        ktrace.range_pop()

    @flyc.jit
    def _epilog(lds_i32, accm, n_block_idx, m_row, j, args, lane, wave):
        """CShuffle the 32 x 2*g2_bn tile (waves 0-3 / 4-7: one n-block each)
        and store bf16(acc * w[t, j]) rows write-through into sh_out[j]; rows
        past the call's tokens fall outside the store and weight descriptors."""
        wn = g2_bn // 4
        num_acc_n = wn // 16
        half = wave // fx.Int32(4)
        w4 = wave % fx.Int32(4)
        slab = lds_i32 + half * fx.Int32(SH_BM * g2_bn * 4)
        lds_f = lds_typed_ptr(slab, T.f32)
        ld16 = lane // fx.Int32(16)
        lm16 = lane % fx.Int32(16)
        for i in range_constexpr(SH_BM // 16):
            row_base = fx.Int32(i * 16) + ld16 * fx.Int32(4)
            for jj in range_constexpr(num_acc_n):
                col = w4 * fx.Int32(wn) + fx.Int32(jj * 16) + lm16
                vec = fx.Vector(accm[i][jj])
                for v in range_constexpr(4):
                    lds_f[(row_base + fx.Int32(v)) * fx.Int32(g2_bn) + col] = fx.Float32(vec[v])
        fx.barrier()
        tpr = g2_bn // 8
        rpw = 64 // tpr
        rpp = 4 * rpw
        # Opaque per-unit zero: keeps the lane row/LDS addresses inside the
        # claim loop (as loop invariants LICM hoists them to kernel entry,
        # live across both GEMM bodies).
        opq = (n_block_idx < fx.Int32(0)).select(n_block_idx, fx.Int32(0))
        row0 = w4 * fx.Int32(rpw) + lane // fx.Int32(tpr) + opq
        col = (lane % fx.Int32(tpr)) * fx.Int32(8)
        tokens = args.tokens
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(
            _ws(args, "out") + fx.Int64(j) * fx.Int64(int(L["out_plane"])),
            num_records_bytes=tokens * fx.Int32(hidden * 2))
        w_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(args.wts), num_records_bytes=tokens * fx.Int32(n * 4))
        rows = []
        for it in range_constexpr(SH_BM // rpp):
            row = row0 + fx.Int32(it * rpp)
            grow = m_row + row
            w = fx.Float32(buffer_ops.buffer_load(
                w_rsrc, grow * fx.Int32(n) + j, vec_width=1, dtype=T.f32))
            rows.append((row, grow, w))
        for k in range_constexpr(len(rows)):
            row, grow, w = rows[k]
            v8 = fx.Vector(lds_vec_load(slab, (row * fx.Int32(g2_bn) + col) * fx.Int32(4),
                                        fx.Vector.make_type(8, fx.Float32), fx.Float32, align=16))
            pk = fx.Vector.from_elements([v8[i] * w for i in range_constexpr(8)],
                                         fx.Float32).to(fx.BFloat16)
            boff = (grow * fx.Int32(hidden) + n_block_idx * fx.Int32(g2_bn) + col) * fx.Int32(2)
            buffer_ops.buffer_store(fx.Vector(pk).bitcast(fx.Int32), out_rsrc, boff,
                                    cache_modifier=_WT, offset_is_bytes=True)

    @flyc.jit
    def _g2_unit(lds_ptr, gen32, v, mt_n, g2_total, args, lane, wave, tx):
        g2_n = mt_n * fx.Int32(np2)
        j = v // g2_n
        r = v - j * g2_n
        npair = r // mt_n
        mt = r - npair * mt_n
        ktrace.range_push("S1 shared g2", v)
        lds_i32 = fx.Int32(fx.ptrtoint(lds_ptr))
        ready = _ws(args, "ready") + fx.Int64(j * fx.Int32(mtiles_max) + mt) * fx.Int64(4)

        def _ready():
            # W2 prologue loads are in flight; wait for this m-tile's GEMM1.
            ktrace.range_push("wait:shared h1", v)
            if tx == fx.Int32(0):
                rv = fx.Int32(comm2.load_i32_global_system_relaxed(ready))
                while rv != gen32:
                    fx.rocdl.s_sleep(_SLEEP)
                    rv = fx.Int32(comm2.load_i32_global_system_relaxed(ready))
            fx.barrier()
            ktrace.range_pop()
            return None

        m_row = mt * fx.Int32(SH_BM)
        accm, _m_row, n_block_idx, _n_out = gemm2_compute_pipe(
            lds_i32,
            _ws(args, "h1s") + fx.Int64(j) * fx.Int64(int(L["h1s_plane"])),
            args.w2, args.w2s, fx.Int64(0),
            _ws(args, "h1q") + fx.Int64(j) * fx.Int64(int(L["h1q_plane"])),
            fx.Int32(0), npair * fx.Int32(2) + wave // fx.Int32(4), lane, wave,
            fx.Int32(inter), fx.Int32(hidden),
            BM=SH_BM, BN=g2_bn, BK=256, INTER_MAX=inter, aStages=3, explicit_a_row=m_row,
            NW=8, a_dtype=a_dtype, b_stages=4, ready_fn=_ready, as_lds_off=g2_as_off,
            a_look=a_look, expert=j, a_aux=_SC1)
        _epilog(lds_i32, accm, n_block_idx, m_row, j, args, lane, wave)
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.barrier()
        if tx == fx.Int32(0):
            cnt = _ws(args, "g2cnt")
            old = comm2.atomic_add_agent_deferred(cnt, fx.Int32(1))
            if old == g2_total - fx.Int32(1):
                comm2.store_i32_global_system_relaxed(cnt, fx.Int32(0))
                comm2.store_i32_global_system_relaxed(_ws(args, "done"), gen32)
        ktrace.range_pop()

    @flyc.jit
    def drain(lds_ptr, gen, args):
        tx = fx.Int32(fx.thread_idx.x)
        lane = tx & fx.Int32(63)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, (tx // fx.Int32(64)).ir_value()))
        # Uniform: as a VGPR the generation lived across both GEMM bodies and
        # spilled to scratch in the "pre" kernel (sh_isa2, scratch_store/load
        # around the ready-word publish).
        gen32 = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(gen).ir_value()))
        mt_n = (args.tokens + fx.Int32(SH_BM - 1)) // fx.Int32(SH_BM)
        g1_total = mt_n * fx.Int32(nb1 * n)
        g2_total = mt_n * fx.Int32(np2 * n)
        total = g1_total + g2_total
        last_claim = total + fx.Int32(participants - 1)
        head = _ws(args, "head")
        mbox = fx.add_offset(fx.recast_iter(fx.Int32, lds_ptr), mbox_off // 4)
        mbox_view = fx.make_view(mbox, fx.make_layout(1, 1))
        ktrace.range_push("S shared drain")
        # The caller's last LDS use (Stage1 roles / kernel1) is done CTA-wide.
        fx.barrier()
        go = fx.Int32(1)
        while go != fx.Int32(0):
            if tx == fx.Int32(0):
                u0 = comm2.atomic_add_agent_deferred(head, fx.Int32(1))
                fx.ptr_store(Vec.from_elements([u0], fx.Int32), mbox)
                if u0 == last_claim:
                    # The launch's last claim: rewind the head for the next one.
                    comm2.store_i32_global_system_relaxed(head, fx.Int32(0))
            fx.barrier()
            u = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(Vec(mbox_view.load())[0]).ir_value()))
            if u < g1_total:
                _g1_unit(lds_ptr, gen32, u, mt_n, args, lane, wave, tx)
            if (u >= g1_total) & (u < total):
                _g2_unit(lds_ptr, gen32, u - g1_total, mt_n, g2_total, args, lane, wave, tx)
            # Every unit ends with a CTA barrier, so the next claim's mailbox
            # store cannot overtake a wave still reading this one.
            go = (u < total).select(fx.Int32(1), fx.Int32(0))
        fx.barrier()
        ktrace.range_pop()

    @flyc.jit
    def combine_wait(gen, args):
        # Thread 0 of a combine CTA, before the chunk's CTA barrier. Without
        # rows no GEMM2 unit runs and nothing is added (the loads are all OOB).
        if args.tokens > fx.Int32(0):
            done = _ws(args, "done")
            gen32 = fx.Int32(gen)
            dv = fx.Int32(comm2.load_i32_global_system_relaxed(done))
            while dv != gen32:
                fx.rocdl.s_sleep(_SLEEP)
                dv = fx.Int32(comm2.load_i32_global_system_relaxed(done))

    def combine_loads(token, col, args):
        """N SC1 loads of 8 BF16 of sh_out[j][token][col:col+8], j ascending;
        rows at or past the call's tokens read zero (descriptor bound)."""
        out = []
        for j in range(n):
            rsrc = buffer_ops.create_buffer_resource_from_addr(
                _ws(args, "out") + fx.Int64(j * int(L["out_plane"])),
                num_records_bytes=args.tokens * fx.Int32(hidden * 2))
            out.append(buffer_ops.buffer_load(
                rsrc, (token * fx.Int32(hidden) + col) // fx.Int32(2), vec_width=4,
                dtype=T.i32, cache_modifier=_SC1))
        return out

    return SimpleNamespace(lds_bytes=lds_bytes, drain=drain, combine_wait=combine_wait,
                           combine_loads=combine_loads, n=n, mode=mode,
                           participants=participants, nb1=nb1, np2=np2)
