# SPDX-License-Identifier: MIT
"""GEMM2 core with a compile-time unrolled K loop (fp8 or fp4 A, fp4 B)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float32, Int32, T
from flydsl.expr.typing import Vector as Vec

from ..mxfp4_gemm_common import (
    _buffer_rsrc,
    _lds_ptr3,
    _lds_swizzle_mask,
    global_typed_ptr,
    kBS_stride_k0_dw,
    lds_swizzle_mask_f8,
)
from ..tensor_shim import buf_copy_load, ptr_buf_tensor
from .gemm import mma_one_j, scale_mma_atoms, scale_view


def a2_scale_lds_rounds(BM, INTER_MAX, NW):
    """LDS DMA rounds (NW 1 KiB blocks each) for one unit's A scales: BM/32 chunks x INTER_MAX/256 x 256 B."""
    nbytes = (BM // 32) * (INTER_MAX // 256) * 256
    return -(-nbytes // (NW * 1024))


def a2_scale_lds_bytes(BM, INTER_MAX, NW):
    """LDS bytes the A-scale DMA of gemm2_compute_pipe(as_lds_off=...) writes."""
    return a2_scale_lds_rounds(BM, INTER_MAX, NW) * NW * 1024


@flyc.jit
def gemm2_compute_pipe(
    lds_base_i32,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_aq,
    i32_max_m_blocks,
    bx_i32,
    lane,
    wave,
    i32_inter,
    i32_hidden,
    *,
    BM,
    BN=256,
    BK=256,
    INTER_MAX,
    aStages,
    explicit_a_row=None,
    eids_stride=1,
    NW=4,
    a_dtype="fp8",
    b_stages=3,
    ready_fn=None,
    tail_fn=None,
    done_fn=None,
    as_lds_off=None,
    w2_nt=False,
    async_a=False,
    e_val=None,
    a_look=0,
    a_fold=False,
    b_soff=False,
    n_split=False,
):
    """gemm2_compute_v2 with the K loop unrolled at compile time (K = INTER_MAX).

    B and its scales rotate through ``b_stages`` register stages without
    loop-carried copies, so a K step waits only for its own stage instead of
    vmcnt(0). A keeps an LDS DMA ring of aStages slots (aStages-1 steps ahead) but issues the
    DMA and the ds_reads with per-slot alias scopes and a bare s_barrier, so LLVM
    does not wait for every outstanding LDS DMA before reading one slot. The
    caller must not issue A loads itself.

    ready_fn: called after the W2 prologue loads are issued and before anything
    that reads the unit's h1 rows (A and A scales). W2 does not depend on
    Stage1, so its first stages are in flight during the caller's group-ready
    wait. ready_fn must end in a CTA barrier; it may return a callable, run
    after the A prologue is issued (work that may wait on its own loads).
    tail_fn: called a few K steps before the end (after that step's loads);
    done_fn: called after the closing vmcnt(0), before the closing barrier.
    The caller uses them to fetch the next ticket during this unit.
    as_lds_off: byte offset of an LDS region (a2_scale_lds_bytes) that takes the
    unit's A scales in one LDS DMA with the A prologue; each K step then reads
    its scale words from LDS instead of a global load per wave and step. The
    region must lie past the A ring and may overlap the epilogue's slab.
    w2_nt: stream W2 non-temporally (SLC): for units whose expert has one
    m-block, its W2 slice is read once and should not evict reused h1 rows.
    async_a: A (and A-scale) LDS DMA as async copies, one asyncmark group per K
    tile; a K step waits with wait_asyncmark + barrier instead of a volatile
    LDS probe + lgkmcnt(0) (one LDS round trip less per step), and reads its
    A fragments before issuing the next DMA / W2 loads.
    a_look: >0 runs the MFMAs A-fragment-major (16-row chunk, K half) and reads
    each A fragment ``a_look`` fragments ahead of its MFMAs instead of all of
    the step's fragments up front: a_look + 1 fragments (8 VGPRs each for fp8)
    are live instead of BM/16 * 2. Every accumulator still sees its K halves in
    the same order, so results are bitwise identical.
    a_fold: A ds_read addresses as one per-lane VGPR per (K half, 64-byte half)
    plus a constant slot/chunk offset that fits the ds_read offset field
    (otherwise LLVM re-adds slot and column parts with a v_add per read).
    b_soff: W2 loads take the wave-uniform row/K offset in soffset and share
    one lane voffset VGPR.
    n_split (NW=8, BN=128; MEGAMOE_INTERNODE_G2_TAIL half units): all eight
    waves share ONE n_block, 16 columns per wave (one MFMA column block, the
    J = wave % 2 block of the 32-column scale group wave // 2), so a unit reads
    half the W2 bytes of an n_block pair. The wave's B-scale word is shifted
    right by 8 * (wave % 2) so the MFMA's even scale byte select picks the
    same E8M0 byte the paired path uses: every output element sees the same A,
    B, scales and K order, so results are bitwise those of the paired path.
    """
    assert a_dtype in ("fp8", "fp4") and BK == 256 and BM >= 32 and NW in (4, 8)
    assert aStages >= 2 and b_stages >= 2
    is_f8_a = a_dtype == "fp8"
    a_pack = 1 if is_f8_a else 2
    A_AHEAD = aStages - 1  # A DMA runs this many K steps ahead
    if const_expr(n_split):
        assert NW == 8 and BN == 128
        # Opaque per-unit zero (bx_i32 >= 0): the half body's lane/wave
        # addresses stay per-unit values. As loop invariants MachineLICM hoists
        # them to kernel entry, live across the full-unit K loops (t256..1024:
        # 36..136 VGPR spills, scratch inside the K loop; t128 +26 VGPR).
        _opq = (bx_i32 < fx.Int32(0)).select(bx_i32, fx.Int32(0))
        lane = lane + _opq
        wave = wave + _opq
    wave_c = wave % fx.Int32(4) if (NW == 8 and not n_split) else wave
    WN = BN // 8 if n_split else BN // 4  # columns per wave
    KH_TILE_A = BK // a_pack  # A bytes per row and K tile: 256 (fp8) / 128 (fp4)
    lanes_per_row = KH_TILE_A // 16  # one LDS DMA moves 64 lanes x 16 B
    rows_per_call = 64 // lanes_per_row  # 4 (fp8) / 8 (fp4) rows per DMA
    # With more waves than row groups (fp4 BM32: 4 groups, 8 waves) wave w and
    # w + A_NW load the same rows into the same LDS bytes: the duplicate DMA carries
    # identical data, and every wave waits for its own DMA before the step barrier.
    # (Guarding the DMA with a runtime "if wave < A_NW" here gave wrong results.)
    A_NW = min(NW, BM // rows_per_call)
    wave_a = (
        wave % fx.Int32(A_NW) if A_NW < NW else wave
    )  # this wave's A row group owner
    rows_per_wave = BM // A_NW
    assert rows_per_wave % rows_per_call == 0
    n_row_groups = rows_per_wave // rows_per_call
    kMChunks = BM // 16
    kHalves = BK // 128
    numAccN = WN // 16
    nPairs = max(1, numAccN // 2)
    kScaleSubBlocks = kMChunks // 2
    slot_bytes = BM * KH_TILE_A
    K_TILES = INTER_MAX // BK
    K_rt = fx.Int32(i32_inter)
    K_BYTES = K_rt // fx.Int32(a_pack)  # A row stride bytes
    kc_rt = K_rt // 256
    kAS_per_chunk_dw = kc_rt * 64
    kBS_stride_n0_dw = kc_rt * 64
    N_OUT_rt = fx.Int32(i32_hidden)
    kbs_per_expert_dw = (N_OUT_rt // 32) * kBS_stride_n0_dw
    num_n_blocks = N_OUT_rt // fx.Int32(BN)
    KH4 = K_rt // 8
    K_SCALE_CHUNKS_MAX = INTER_MAX // 256

    m_block_idx = bx_i32 // num_n_blocks
    n_block_idx = bx_i32 - m_block_idx * num_n_blocks
    eids_ptr = global_typed_ptr(arg_eids, T.i32)
    e_idx = m_block_idx if eids_stride == 1 else m_block_idx * fx.Int32(eids_stride)
    # e_val: the unit's expert id, already loaded by the caller (with its
    # other unit-start loads), instead of a load here.
    e = rocdl.readfirstlane(T.i32, eids_ptr[e_idx]) if e_val is None else e_val
    m_row = m_block_idx * BM
    a_row = m_row if explicit_a_row is None else fx.Int32(explicit_a_row)
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    mma_atoms = scale_mma_atoms(a_dtype)
    AS_LDS = as_lds_off is not None
    # Scope aStages: the A-scale region (as_lds_off), disjoint from every A slot.
    n_scopes = aStages + (1 if AS_LDS else 0)

    _dom = '#llvm.alias_scope_domain<id = distinct[0]<>, description = "gmm2_lds">'
    _sc = _ir.ArrayAttr(
        _ir.Attribute.parse(
            "["
            + ", ".join(
                f"#llvm.alias_scope<id = distinct[{i + 1}]<>, domain = {_dom}>"
                for i in range(n_scopes)
            )
            + "]"
        )
    )
    _scopes = [_sc[i] for i in range(n_scopes)]

    def _scope_attrs(idx):
        return {
            "alias_scopes": _ir.ArrayAttr.get([_scopes[idx]]),
            "noalias_scopes": _ir.ArrayAttr.get(
                [_scopes[j] for j in range(n_scopes) if j != idx]
            ),
        }

    def _swz(row):
        return (
            lds_swizzle_mask_f8(row, KH_TILE_A) if is_f8_a else _lds_swizzle_mask(row)
        )

    def _lds_dma(rsrc, lds_ptr, voff, soff, scope):
        # 16 B per lane. Raw ops: the LDS-DMA copy atoms take no alias scope
        # (sync) / cache policy; the scope keeps LLVM from waiting on every DMA
        # in flight before an LDS read of another slot.
        if const_expr(async_a):
            # Async: completion only through asyncmark / wait_asyncmark.
            rocdl.raw_ptr_buffer_load_async_lds(
                rsrc,
                lds_ptr,
                fx.Int32(16).ir_value(),
                fx.Int32(voff).ir_value(),
                fx.Int32(soff).ir_value(),
                fx.Int32(0).ir_value(),
                aux=_ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), 0),
            )
        else:
            rocdl.raw_ptr_buffer_load_lds(
                rsrc, lds_ptr, fx.Int32(16), voff, soff, fx.Int32(0), fx.Int32(0),
                **_scope_attrs(scope),
            )

    # A: one buffer descriptor per unit; one LDS DMA moves 64 lanes x 16 B.
    a_rsrc = _buffer_rsrc(
        fx.Int64(arg_aq) + fx.Int64(a_row) * fx.Int64(K_BYTES),
        fx.Int64(BM) * fx.Int64(K_BYTES),
    )
    a_lane_row = lane // fx.Int32(lanes_per_row)
    a_lane_col = (lane % fx.Int32(lanes_per_row)) * fx.Int32(16)
    a_voff = []
    for g in range_constexpr(n_row_groups):
        tile_row = (
            wave_a * fx.Int32(rows_per_wave) + fx.Int32(g * rows_per_call) + a_lane_row
        )
        a_voff.append((a_lane_col ^ _swz(tile_row)) + tile_row * K_BYTES)

    def issue_a(kt):
        slot = kt % aStages
        for g in range_constexpr(n_row_groups):
            lds_off = fx.Int32(slot * slot_bytes) + (
                wave_a * fx.Int32(rows_per_wave) + fx.Int32(g * rows_per_call)
            ) * fx.Int32(KH_TILE_A)
            _lds_dma(
                a_rsrc,
                _lds_ptr3(lds_base_i32, lds_off),
                a_voff[g],
                fx.Int32(kt * KH_TILE_A),
                slot,
            )

    a_mask = _swz(lane_mod_16)
    A_NDW = 8 if is_f8_a else 4  # dwords of one 16x128-K A fragment per lane
    a_frags = [
        [fx.make_rmem_tensor(A_NDW, Int32) for _ in range_constexpr(kHalves)]
        for _ in range_constexpr(kMChunks)
    ]

    A_KCOL = 128 if is_f8_a else 64  # A bytes per row and K half
    A_NH = 2 if is_f8_a else 1  # 16-byte reads per fragment (64-byte halves)
    if const_expr(a_fold):
        # Per-lane part of each (K half, 64-byte half) read address, hoisted
        # once; the slot and 16-row chunk offsets are added as constants.
        a_rd_lane = [
            [
                lds_base_i32
                + lane_mod_16 * fx.Int32(KH_TILE_A)
                + (
                    (lane_div_16 * fx.Int32(16) + fx.Int32(k * A_KCOL + h * 64))
                    ^ a_mask
                )
                for h in range_constexpr(A_NH)
            ]
            for k in range_constexpr(kHalves)
        ]

    def _a_rd_ptr(slot, i, k, h):
        if const_expr(a_fold):
            return _lds_ptr3(
                a_rd_lane[k][h], fx.Int32(slot * slot_bytes + i * 16 * KH_TILE_A)
            )
        col0 = lane_div_16 * fx.Int32(16) + fx.Int32(k * A_KCOL)
        row_off = fx.Int32(slot * slot_bytes) + (
            lane_mod_16 + fx.Int32(i * 16)
        ) * fx.Int32(KH_TILE_A)
        return _lds_ptr3(lds_base_i32, row_off + ((col0 + fx.Int32(h * 64)) ^ a_mask))

    def read_a_frag(kt, i, k):
        slot = kt % aStages
        parts = [
            Vec(
                llvm.LoadOp(
                    Vec.make_type(4, fx.Int32),
                    _a_rd_ptr(slot, i, k, h),
                    alignment=16,
                    **_scope_attrs(slot),
                ).result
            )
            for h in range_constexpr(A_NH)
        ]
        if const_expr(A_NH == 1):
            a_frags[i][k].store(parts[0])
        else:
            a_frags[i][k].store(
                Vec.from_elements(
                    [parts[0][j] for j in range_constexpr(4)]
                    + [parts[1][j] for j in range_constexpr(4)],
                    fx.Int32,
                )
            )

    # A fragments in MFMA order for a_look (chunk-major, then K half).
    a_groups = [(i, k) for i in range(kMChunks) for k in range(kHalves)]
    A_LOOK = min(int(a_look), len(a_groups))

    def read_a(kt):
        if const_expr(A_LOOK > 0):
            for g in range_constexpr(A_LOOK):
                read_a_frag(kt, *a_groups[g])
            return
        for k in range_constexpr(kHalves):
            for i in range_constexpr(kMChunks):
                read_a_frag(kt, i, k)

    sc_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
    asc_per_mb = fx.Int32(kScaleSubBlocks) * kAS_per_chunk_dw * 4
    asc_num = fx.Int64(i32_max_m_blocks) * fx.Int64(asc_per_mb)
    scale_chunk0 = a_row // 32
    ascale_views = []
    for sub in range_constexpr(kScaleSubBlocks):
        base_dw = (scale_chunk0 + fx.Int32(sub)) * kAS_per_chunk_dw
        ascale_views.append(
            scale_view(
                arg_ascale,
                base_dw,
                K_SCALE_CHUNKS_MAX,
                k0_stride_dw=64,
                num_records_bytes=asc_num - fx.Int64(base_dw) * 4,
            )
        )
    sc_frag_tmpl = ascale_views[0][0, 0, 0, None]

    if const_expr(AS_LDS):
        # The unit's A scales (kScaleSubBlocks 32-row chunks x every K chunk,
        # contiguous in memory) go to LDS in whole rounds of NW 1 KiB blocks;
        # bytes past the real extent read as zero (buffer bounds).
        as_rounds = a2_scale_lds_rounds(BM, INTER_MAX, NW)
        as_rsrc = _buffer_rsrc(
            fx.Int64(arg_ascale)
            + fx.Int64(scale_chunk0 * kAS_per_chunk_dw) * fx.Int64(4),
            fx.Int64(kScaleSubBlocks) * fx.Int64(kAS_per_chunk_dw) * fx.Int64(4),
        )
        as_sub_bytes = kAS_per_chunk_dw * fx.Int32(4)

        def issue_a_scales():
            for r in range_constexpr(as_rounds):
                blk_off = (fx.Int32(r * NW) + wave) * fx.Int32(1024)
                # Raw LDS DMA with an alias scope: fx.copy's LDS-DMA atom has no
                # scope, and without one LLVM waits for every outstanding A DMA
                # before the first scale read (same reason as issue_a).
                _lds_dma(
                    as_rsrc,
                    _lds_ptr3(lds_base_i32, fx.Int32(as_lds_off) + blk_off),
                    blk_off + lane * fx.Int32(16),
                    fx.Int32(0),
                    aStages,
                )

        def read_a_scales(kt):
            out = []
            for sub in range_constexpr(kScaleSubBlocks):
                off = (
                    fx.Int32(as_lds_off)
                    + (fx.Int32(kt * 64) + lane) * fx.Int32(4)
                    + fx.Int32(sub) * as_sub_bytes
                )
                out.append(
                    Vec(
                        llvm.LoadOp(
                            Vec.make_type(1, fx.Int32),
                            _lds_ptr3(lds_base_i32, off),
                            alignment=4,
                            **_scope_attrs(aStages),
                        ).result
                    )[0]
                )
            return out

    # B: the per-lane offset in 16-byte units is base + lane (lane_div_16*16 + lane_mod_16).
    bq_buffer = ptr_buf_tensor(arg_bq, fx.Int32, unit_elems=4)
    bq_base16 = [
        rocdl.readfirstlane(
            T.i32,
            ((e * N_OUT_rt + n_block_idx * BN + wave_c * WN + j * 16) * KH4)
            // fx.Int32(4),
        )
        for j in range_constexpr(numAccN)
    ]
    if const_expr(n_split):
        # 32-column scale group of this wave's 16 columns; J parity via the shift.
        mni_base = n_block_idx * (BN // 32) + wave // fx.Int32(2)
        bs_shift = (wave % fx.Int32(2)) * fx.Int32(8)
    else:
        mni_base = n_block_idx * (BN // 16 // 2) + wave_c * (BN // 64 // 2)
    bscale_views = [
        scale_view(
            arg_bscale,
            e * kbs_per_expert_dw + (mni_base + mw) * kBS_stride_n0_dw,
            K_SCALE_CHUNKS_MAX,
            k0_stride_dw=kBS_stride_k0_dw,
        )
        for mw in range_constexpr(nPairs)
    ]
    if const_expr(b_soff):
        bq_rsrc = _buffer_rsrc(fx.Int64(arg_bq), fx.Int64(0xFFFFFFFF))
        b_lane_voff = lane * fx.Int32(16)
    frag_tmpl = fx.make_rmem_tensor(4, Int32)
    st_bq = [
        [
            [fx.make_fragment_like(frag_tmpl) for _ in range_constexpr(kHalves)]
            for _ in range_constexpr(numAccN)
        ]
        for _ in range_constexpr(b_stages)
    ]
    st_bs = [
        [fx.make_fragment_like(sc_frag_tmpl) for _ in range_constexpr(nPairs)]
        for _ in range_constexpr(b_stages)
    ]
    st_sa = [
        [fx.make_fragment_like(sc_frag_tmpl) for _ in range_constexpr(kScaleSubBlocks)]
        for _ in range_constexpr(b_stages)
    ]

    def _load_b(j, half, kt):
        if const_expr(b_soff):
            # Raw buffer load: the copy atom puts the whole offset in voffset
            # (one VGPR per J and K-step pair, ~72 live at t1024); here the
            # wave-uniform part goes to soffset and every W2 load shares one
            # lane VGPR (the constant half offset folds into the imm field).
            return Vec(
                rocdl.raw_ptr_buffer_load(
                    Vec.make_type(4, fx.Int32),
                    bq_rsrc,
                    (b_lane_voff + fx.Int32(half * 1024)).ir_value(),
                    (
                        (fx.Int32(bq_base16[j]) + fx.Int32(kt * kHalves * 64))
                        * fx.Int32(16)
                    ).ir_value(),
                    aux=_ir.IntegerAttr.get(
                        _ir.IntegerType.get_signless(32), 2 if w2_nt else 0
                    ),
                )
            )
        return Vec(
            buf_copy_load(
                bq_buffer,
                bq_base16[j] + lane + fx.Int32(kt * kHalves * 64 + half * 64),
                fx.Int32,
                unit_elems=4,
                cache_modifier=2 if w2_nt else 0,
            )
        )

    def issue_b(kt, w2=True, a_sc=not AS_LDS):
        s = kt % b_stages
        if const_expr(a_sc and not w2):
            for sub in range_constexpr(kScaleSubBlocks):
                fx.copy(
                    sc_copy_atom,
                    ascale_views[sub][lane_div_16, lane_mod_16, kt, None],
                    st_sa[s][sub],
                )
            return
        for j in range_constexpr(numAccN):
            for half in range_constexpr(kHalves):
                st_bq[s][j][half].store(_load_b(j, half, kt))
        for mw in range_constexpr(nPairs):
            fx.copy(
                sc_copy_atom,
                bscale_views[mw][lane_div_16, lane_mod_16, kt, None],
                st_bs[s][mw],
            )
        if const_expr(a_sc):
            for sub in range_constexpr(kScaleSubBlocks):
                fx.copy(
                    sc_copy_atom,
                    ascale_views[sub][lane_div_16, lane_mod_16, kt, None],
                    st_sa[s][sub],
                )

    zero4 = fx.full(4, 0.0, Float32)
    c_frags = [
        [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(numAccN)]
        for _ in range_constexpr(kMChunks)
    ]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            c_frags[i][J].store(zero4)

    def emit_a(kt):
        if const_expr(kt < K_TILES):
            issue_a(kt)
            if const_expr(async_a):
                rocdl.asyncmark()  # one group per K tile (A(0)'s holds the A scales)

    def emit_b(kt):
        if const_expr(kt < K_TILES):
            issue_b(kt)

    def emit_a_scales():
        # Before A(0): vmcnt retires in order, so the step-0 wait for A(0)
        # also covers this wave's scale DMA, and the step-0 barrier publishes
        # every wave's.
        if const_expr(AS_LDS):
            issue_a_scales()
            rocdl.sched_barrier(0)

    if const_expr(ready_fn is None):
        emit_a_scales()
        for kt in range_constexpr(A_AHEAD):
            emit_a(kt)
        for kt in range_constexpr(b_stages - 1):
            emit_b(kt)
    else:
        # W2 prologue first: it only needs the expert id, not Stage1's rows.
        for kt in range_constexpr(min(b_stages - 1, K_TILES)):
            issue_b(kt, a_sc=False)
        rocdl.sched_barrier(0)
        post_ready = ready_fn()
        rocdl.sched_barrier(0)
        emit_a_scales()
        for kt in range_constexpr(A_AHEAD):
            emit_a(kt)
        if const_expr(not AS_LDS):
            for kt in range_constexpr(min(b_stages - 1, K_TILES)):
                issue_b(kt, w2=False)
        if const_expr(post_ready is not None):
            post_ready()
    TAIL_KT = max(0, K_TILES - 3)
    for kt in range_constexpr(K_TILES):
        s = kt % b_stages
        if const_expr(async_a):
            # A(0..min(K, kt+A_AHEAD)-1) are issued; all but the groups after
            # A(kt) must be done. The slot refilled below was read in step
            # kt-1, whose MFMAs already consumed those reads; the barrier
            # orders them (every wave) before the refill and publishes A(kt).
            rocdl.wait_asyncmark(min(K_TILES - 1, kt + A_AHEAD - 1) - kt)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
            # A fragments first: their LDS latency overlaps the VMEM issue below.
            if const_expr(AS_LDS):
                sa = read_a_scales(kt)
            read_a(kt)
            rocdl.sched_barrier(0)
        else:
            # A scoped volatile probe of slot kt makes LLVM wait exactly for this
            # wave's DMA into that slot (the compiler reorders the B loads, so a
            # hand-counted vmcnt is not reliable). lgkmcnt(0) also retires every
            # read of the slot refilled below; the barrier publishes A(kt).
            llvm.LoadOp(
                T.i32,
                _lds_ptr3(lds_base_i32, fx.Int32((kt % aStages) * slot_bytes)),
                alignment=4,
                volatile_=True,
                **_scope_attrs(kt % aStages),
            )
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            rocdl.sched_barrier(0)
        emit_a(kt + A_AHEAD)
        # Keep the A DMA ahead of this step's B loads: vmcnt retires in issue
        # order, and LLVM put the DMA last, so waiting for A(kt) also waited for
        # B(kt+1) and the 4th B stage bought no lookahead (dbg_t128.s 21547).
        rocdl.sched_barrier(0)
        emit_b(kt + b_stages - 1)
        if const_expr(tail_fn is not None and kt == TAIL_KT):
            tail_fn()
        rocdl.sched_barrier(0)
        if const_expr(not async_a):
            if const_expr(AS_LDS):
                sa = read_a_scales(kt)
            read_a(kt)
        if const_expr(not AS_LDS):
            sa = [Vec(st_sa[s][sub].load())[0] for sub in range_constexpr(kScaleSubBlocks)]
        sbw = [Vec(st_bs[s][mni].load())[0] for mni in range_constexpr(nPairs)]
        if const_expr(n_split):
            sbw = [fx.Int32(v).shrui(bs_shift) for v in sbw]
        rocdl.s_setprio(1)
        if const_expr(A_LOOK > 0):
            # A-fragment-major: fragment g + A_LOOK is read before group g's
            # MFMAs (sched_barrier keeps LLVM from hoisting every read up front).
            for g in range_constexpr(len(a_groups)):
                i, k = a_groups[g]
                if const_expr(g + A_LOOK < len(a_groups)):
                    read_a_frag(kt, *a_groups[g + A_LOOK])
                    rocdl.sched_barrier(0)
                for J in range_constexpr(numAccN):
                    fx.gemm(
                        mma_atoms[(2 * k + i % 2, 2 * k + J % 2)],
                        c_frags[i][J],
                        a_frags[i][k],
                        st_bq[s][J][k],
                        c_frags[i][J],
                        scale_a=sa[i // 2],
                        scale_b=sbw[J // 2],
                    )
        order = (
            []
            if A_LOOK > 0
            else [(J, sub) for J in range(numAccN) for sub in range(kScaleSubBlocks)]
        )
        for oi in range_constexpr(len(order)):
            J, sub = order[oi]
            mma_one_j(
                J,
                J % 2,
                sa[sub],
                sbw[J // 2],
                st_bq[s],
                a_frags,
                c_frags,
                mma_atoms,
                i0=2 * sub,
                k_halves=kHalves,
            )
        rocdl.s_setprio(0)
        rocdl.sched_barrier(0)
    # The epilogue reuses the A ring as its accumulator slab.
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    if const_expr(done_fn is not None):
        rocdl.sched_barrier(0)
        done_fn()
    rocdl.s_barrier()
    accm_vecs = [
        [c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)
    ]
    return accm_vecs, m_row, n_block_idx, N_OUT_rt
