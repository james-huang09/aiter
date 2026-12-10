# SPDX-License-Identifier: MIT
"""Stage2 of MegaMoEInternode: two device bodies.

kernel1 (``megamoe_k1_*``) computes GEMM2 and pushes weighted BF16 rows into
the node-local plane-slot inbox. It uses MegaMoEV2's ``gemm2_compute_v2`` core;
the EP16 epilogue targets the GPU with the owner's local index on this node
and publishes its arrival flag.

kernel2 (``megamoe_k2_*``) reduces within the node, sends over the rail, then
reduces across nodes and unpermutes output.

Neither has a launch of its own: both are inlined, on the same CTAs, by the
operator's single kernel (``single_kernel.py``). ``compile_stage2_fused``
also provides a standalone fused Stage2 helper.

All CTAs pass through three phases rather than keeping fixed role partitions:

  Phase 1: Each CTA owns chunks, reads plane_slot_inbox with slot masks, and
           writes per-token node partials to node_accumulator. For remote-plane
           chunks, the same CTA posts a contiguous aggregate PUT WQE without
           ringing the doorbell, then increments wqe_posted[qp].

  Phase 2: The first NUM_QP CTAs each handle one QP in wave0. Wait for that
           QP's WQEs, publish return_group_ready for its chunks, and flush once
           to ring the doorbell. QPs need no ordering or shared barrier.

  Phase 3: All CTAs perform inter-node reduction. Phase 1 already reduced node
           partials; remote_partial_rx contains the peer's reduced values.
           Add and unpermute on chunk arrival without a global barrier.

Shapes are parameterized. Handle tail chunks when tokens is not divisible
by num_qp*chunk, rather than imposing the reference implementation's
"no tail transport here" divisibility restriction.
"""

import os
from types import SimpleNamespace

import flydsl.compiler as flyc
from flydsl.expr import ktrace
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float32, Int8, T
from flydsl.runtime.device import get_rocm_arch

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    invalidate_l1 as _invalidate_l1,
)

from .. import dpp_utils
from ..mxfp4_gemm_common import _fabs_f32 as fabs_f32
from ..mxfp4_gemm_common import global_typed_ptr, lds_typed_ptr, lds_vec_load
from ..tensor_shim import buf_copy_load, buf_copy_store, ptr_buf_tensor
from . import communication as comm
from .buffer_addressing import (
    region_local_address,
    region_local_dev_comm,
    region_lsa_address,
    region_window_address,
)
from .communication import RailGda
from .communication import ccqe_enabled as _rail_ccqe
from .gemm import gemm2_compute_v2, issue_a_load_lds_dt, kStages
from .gemm2_pipe import a2_scale_lds_bytes, gemm2_compute_pipe
from .layout import MAX_FUSED_MODEL_DIM
from .mega_moe_internode_config import GEMM2_BNS

# Keep constexpr and runtime guards separate (local SIM102/SIM114 exemptions).
# Raw loads/atomics preserve system scope, ordering and element-offset units;
# scaled MFMA SSA fragments retain the tuned instruction and rounding contract.
_BUFFER_OFFSET_ABI_BYTES = 1 << 31
# Tile shape: 32-row M tiles (one Stage1 tile each), K step 256.
BM = 32
BK = 256
# Workgroups are dispatched round-robin over the 8 XCDs (SPX mode).
NUM_XCD = 8


def _store_global_x4_wt(addr, vec_i32x4):
    """One 16-byte system write-through store (sc0 sc1 nt, pay_cm 19) at a per-lane
    64-bit address. Raw asm: FlyDSL's ptr_store has no cache-policy operand, and a
    buffer store needs one wave-uniform resource while these rows go to different
    peers. The hazard recognizer cannot see into inline asm, and gfx950 needs two
    wait states before a VALU may overwrite the data VGPRs of a wide store
    (as gemm_a16w16_gfx950_utils.store_global_f32_vec)."""
    from flydsl._mlir.dialects import llvm as _llvm

    ptr_ty = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 1)
    _llvm.InlineAsmOp(
        None,
        [fx.to_llvm_ptr(fx.inttoptr(ptr_ty, fx.Int64(addr))), vec_i32x4.ir_value()],
        "global_store_dwordx4 $0, $1, off sc0 sc1 nt\n\ts_nop 1",
        "v,v",
        has_side_effects=True,
    )


# fmt: off
def _scatter_bf16_rows_wide(lds_acc_base, n_block_idx, wave, lane, *, BM, BN, NW4, npes, topk,
    log2_max_tok, mask_max_tok, recv_cap, token_nbytes, lds_packed_off, lds_weight_off,
    lds_peer_off, gpus_per_node, PITCH=None):
# fmt: on
    """Weighted BF16 rows of the LDS-staged f32 tile, stored by every lane (MegaMoEV2
    _scatter_bf16_rows_wide): lane l of wave w stores 8 columns (16 B) of tile row
    ``it * NW4 * rpw + w * rpw + l // (BN // 8)``, so one store covers ``rpw = 64 //
    (BN // 8)`` rows where the per-wave scatter covers one row with BN // 8 lanes.
    Each lane reads its row's route, weight and peer base from LDS itself (no
    readfirstlane chain per row); every pass's LDS reads are issued before the
    first store; invalid rows are masked off. Same f32(acc) * f32(weight) rounded
    once to BF16 at the same destination byte, so the rows are bitwise the same.
    """
    vec = 8
    PITCH = BN if PITCH is None else PITCH
    tpr = BN // vec
    rpw = 64 // tpr
    rows_per_pass = NW4 * rpw
    col = (lane % fx.Int32(tpr)) * fx.Int32(vec)
    # Opaque zero (n_block_idx >= 0) makes the row addresses per-unit values:
    # as loop invariants MachineLICM hoisted every pass's LDS meta/acc address
    # out of the persistent unit loop and spilled them under GEMM2 pressure
    # (t1024: 15+9 scratch reloads at the packed/weight reads). MegaMoEV2 epi_lean.
    opq = (n_block_idx < fx.Int32(0)).select(n_block_idx, fx.Int32(0))
    row0 = wave * fx.Int32(rpw) + lane // fx.Int32(tpr) + opq
    col_off = n_block_idx * fx.Int32(BN * 2) + col * fx.Int32(2)
    stores = []
    for it in range_constexpr(BM // rows_per_pass):
        row = row0 + fx.Int32(it * rows_per_pass)
        row_byte_off = row * fx.Int32(4)
        p = fx.Int32(fx.ptr_load(
            lds_typed_ptr(fx.Int32(lds_packed_off) + row_byte_off, T.i32, align=4)))
        weight = fx.Float32(fx.ptr_load(
            lds_typed_ptr(fx.Int32(lds_weight_off) + row_byte_off, T.f32, align=4)))
        t = p & fx.Int32(0x00FFFFFF)
        if const_expr(topk <= 8):
            s = p >> fx.Int32(24)
        else:
            s = p.shrui(fx.Int32(24)) & fx.Int32(0xFF)
        owner_rank = t >> fx.Int32(log2_max_tok)
        dest_lid = t & fx.Int32(mask_max_tok)
        valid = (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (owner_rank < fx.Int32(npes))
        # Local rank l proxies global ranks l and 8+l (see p2p_scatter_epilog).
        dest_pe = owner_rank & fx.Int32(gpus_per_node - 1)
        dest_lid = (owner_rank // fx.Int32(gpus_per_node)) * fx.Int32(1 << log2_max_tok) + dest_lid
        dest_pe_safe = valid.select(dest_pe, fx.Int32(0))
        peer_base = fx.Int64(fx.ptr_load(
            lds_typed_ptr(fx.Int32(lds_peer_off) + dest_pe_safe * fx.Int32(8), T.i64, align=8)))
        v8 = fx.Vector(lds_vec_load(lds_acc_base, (row * fx.Int32(PITCH) + col) * fx.Int32(4),
                                    fx.Vector.make_type(vec, fx.Float32), fx.Float32, align=16))
        pk = fx.Vector.from_elements([v8[i] * weight for i in range_constexpr(vec)],
                                     fx.Float32).to(fx.BFloat16)
        slot = valid.select(dest_lid * fx.Int32(topk) + s, fx.Int32(0))
        addr = (peer_base + fx.Int64(slot) * fx.Int64(token_nbytes) + fx.Int64(col_off))
        stores.append((valid, addr, pk))
    for valid, addr, pk in stores:

        @flyc.jit
        def store_valid_row():
            if valid:
                _store_global_x4_wt(addr, fx.Vector(pk).bitcast(fx.Int32))

        store_valid_row()


# fmt: off
def p2p_scatter_epilog(lds_acc_base, accm, n_block_idx, wave, lane, *, N_OUT, BM, BN, npes, topk,
    log2_max_tok, mask_max_tok, recv_cap, comb_inp_nbytes, lds_packed_off, lds_weight_off,
    lds_peer_off, scatter_vec, gpus_per_node, lds_rowptr_off=None, NW=8, pitch=None,
    drain=True, synced=False, n_split=False):
# fmt: on
    """CShuffle one GEMM2 tile into weighted BF16 rows and scatter them to peers.

    With ``lds_rowptr_off`` (SDMA stage2) each row's destination was resolved
    before the GEMM: an absolute row address in LDS (0 = no row), pointing at
    the local send buffer, this GPU's own landing rows, or -- past the send
    buffer -- the peer's landing row directly.

    NW=8 (two n_blocks per CTA, see gemm2_compute_v2): each four-wave half
    shuffles through its own BM x BN slab and stores its own n_block.

    ``pitch`` (f32 words per staged row, default BN; MEGAMOE_INTERNODE_EPI_PITCH):
    BN + 4 moves each of the four 16-lane row groups of a ds_write_b32 onto its
    own 16 banks (row pitch BN is a multiple of the bank count: 4-way conflict).
    ``drain=False`` (MEGAMOE_INTERNODE_EPI_DRAIN): the payload stores are not
    awaited per tile; the caller drains once before the counter that publishes them.
    ``n_split`` (G2_TAIL half unit, see gemm2_compute_pipe): the eight waves hold
    16 columns each of one n_block; they stage one BM x BN slab and all eight
    scatter it (wide path), same values and destinations as the paired tile.
    """
    EP = BM  # one shuffle pass over the whole tile
    assert EP % 16 == 0
    PITCH = BN if pitch is None else int(pitch)
    if NW == 8 and not n_split:
        lds_acc_base = lds_acc_base + (wave // fx.Int32(4)) * fx.Int32(EP * PITCH * 4)
        wave = wave % fx.Int32(4)
    if n_split:
        # Opaque per-unit zero, see gemm2_compute_pipe(n_split).
        _opq = (n_block_idx < fx.Int32(0)).select(n_block_idx, fx.Int32(0))
        lane = lane + _opq
        wave = wave + _opq
    wave_n = BN // 8 if n_split else BN // 4
    numAccN = wave_n // 16
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    lds_base_fptr = lds_typed_ptr(lds_acc_base, T.f32)

    # SIDefines.h (pre-gfx12): SC0=1, NT=2, SC1=16. System write-through
    # makes payload stores peer-visible once vmcnt retires and avoids evicting w2.
    # Publication relies on this policy; a dirty-L2 payload would need a fence.
    pay_cm = 19
    out_elem_bytes = 2
    token_nbytes = N_OUT * out_elem_bytes
    # Every lane stores 16 B of its own row (MEGAMOE_INTERNODE_WIDE_SCATTER=0: the
    # per-wave row loop below, BN // scatter_vec active lanes and a readfirstlane
    # chain per row). Needs whole rows per wave-store and whole passes per tile.
    _tpr = BN // 8
    wide = (lds_rowptr_off is None
            and os.environ.get("MEGAMOE_INTERNODE_WIDE_SCATTER", "1") != "0"
            and 64 % _tpr == 0 and EP % (4 * (64 // _tpr)) == 0)
    if n_split and not (wide and EP % (8 * (64 // _tpr)) == 0):
        raise ValueError("n_split epilogue needs the wide scatter over 8 waves")

    for ep_pass in range_constexpr(BM // EP):
        # synced (EPI_1BAR): the caller's K loop closed with vmcnt(0)+lgkmcnt(0)
        # and an s_barrier, so every wave's A reads of the slab are done.
        if const_expr(not (synced and ep_pass == 0)):
            fx.barrier()

        for i in range_constexpr(EP // 16):
            row_base = fx.Int32(i * 16) + lane_div_16 * 4
            for J in range_constexpr(numAccN):
                col = wave * fx.Int32(wave_n) + J * 16 + lane_mod_16
                vec = fx.Vector(accm[ep_pass * (EP // 16) + i][J])
                for v in range_constexpr(4):
                    idx = (row_base + v) * PITCH + col
                    lds_base_fptr[idx] = fx.Float32(vec[v])

        fx.barrier()

        if const_expr(wide):
            _scatter_bf16_rows_wide(
                lds_acc_base, n_block_idx, wave, lane, BM=EP, BN=BN, NW4=8 if n_split else 4, npes=npes,
                topk=topk, log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok,
                recv_cap=recv_cap, token_nbytes=token_nbytes, lds_packed_off=lds_packed_off,
                lds_weight_off=lds_weight_off, lds_peer_off=lds_peer_off,
                gpus_per_node=gpus_per_node, PITCH=PITCH)
            continue

        for row_iter in range_constexpr(EP // 4):
            lrow = wave + fx.Int32(row_iter * 4)
            row = lrow + fx.Int32(ep_pass * EP)
            row_byte_off = row * fx.Int32(4)
            p = fx.ptr_load(
                lds_typed_ptr(fx.Int32(lds_packed_off) + row_byte_off, T.i32, align=4)
            )
            weight = fx.ptr_load(
                lds_typed_ptr(fx.Int32(lds_weight_off) + row_byte_off, T.f32, align=4)
            )
            p = rocdl.readfirstlane(T.i32, p.ir_value())
            weight = rocdl.readfirstlane(T.f32, weight.ir_value())
            if const_expr(lds_rowptr_off is not None):
                rp = fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(fx.ptr_load(lds_typed_ptr(
                    fx.Int32(lds_rowptr_off) + row * fx.Int32(8), T.i64, align=8))).ir_value()))
                has_row = rp != fx.Int64(0)
                active = lane < fx.Int32(BN // scatter_vec)
                col = active.select(lane * fx.Int32(scatter_vec), fx.Int32(0))
                idx0 = lrow * fx.Int32(PITCH) + col
                v8 = fx.Vector(lds_vec_load(lds_acc_base, idx0 * fx.Int32(4),
                    fx.Vector.make_type(scatter_vec, fx.Float32), fx.Float32, align=16))
                # SDMA rows are FP8 (1x32 blocks, E8M0 scales after the H bytes):
                # half the bytes for the copy engines.  A 32-column block spans
                # 4 lanes; every lane runs the encode (it shuffles across lanes).
                vals = [fx.Float32(v8[i] * weight) for i in range_constexpr(scatter_vec)]
                words, e8m0 = _fp8_encode8_quad(vals)
                is_ldr = (lane & fx.Int32(3)) == fx.Int32(0)
                # A row without a destination keeps a mapped base (peer table entry
                # 0); its stores are masked off.
                base0 = fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(fx.ptr_load(lds_typed_ptr(
                    fx.Int32(lds_peer_off), T.i64, align=8))).ir_value()))
                row8 = N_OUT + N_OUT // 32
                rsrc = buffer_ops.create_buffer_resource_from_addr(
                    has_row.select(rp, base0), num_records_bytes=fx.Int32(row8))
                colg = n_block_idx * fx.Int32(BN) + col
                ok = has_row & active
                buffer_ops.buffer_store(fx.Vector.from_elements(words, fx.Int32), rsrc,
                    colg // fx.Int32(4), mask=ok, cache_modifier=pay_cm)
                buffer_ops.buffer_store(e8m0.to(fx.Int8), rsrc,
                    fx.Int32(N_OUT) + colg // fx.Int32(32), mask=ok & is_ldr,
                    cache_modifier=pay_cm)
            else:
                t = p & fx.Int32(0x00FFFFFF)
                if const_expr(topk <= 8):
                    # Preserve the established DSV4-Pro instruction sequence.
                    s = p >> fx.Int32(24)
                else:
                    # Slots 8..15 set bit 31, so decode the high byte as unsigned.
                    s = p.shrui(fx.Int32(24)) & fx.Int32(0xFF)
                owner_rank = t >> fx.Int32(log2_max_tok)
                dest_lid = t & fx.Int32(mask_max_tok)
                valid = (t < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (
                    owner_rank < fx.Int32(npes))
                # Local rank l proxies global ranks l and 8+l: the intra-node hop
                # always lands on the GPU whose local index matches the owner's, and
                # the plane says which of that proxy's two identities the token
                # belongs to. Only the remote plane is later shipped over the rail.
                dest_pe = owner_rank & fx.Int32(gpus_per_node - 1)
                dest_lid = (
                    (owner_rank // fx.Int32(gpus_per_node))
                    * fx.Int32(1 << log2_max_tok)
                    + dest_lid
                )
                dest_pe_safe = valid.select(dest_pe, fx.Int32(0))
                peer_base = fx.ptr_load(
                    lds_typed_ptr(
                        fx.Int32(lds_peer_off) + dest_pe_safe * fx.Int32(8),
                        T.i64,
                        align=8,
                    )
                )
                peer_base = rocdl.readfirstlane(T.i64, peer_base.ir_value())
                slot = dest_lid * fx.Int32(topk) + s

                row_base = slot * fx.Int32(token_nbytes)
                row_off = row_base + n_block_idx * fx.Int32(BN * out_elem_bytes)

                # Inactive lanes read safe LDS and issue a bounded OOB store.
                active = lane < fx.Int32(BN // scatter_vec)
                col = active.select(lane * fx.Int32(scatter_vec), fx.Int32(0))
                idx0 = lrow * fx.Int32(PITCH) + col
                v8 = fx.Vector(
                    lds_vec_load(
                        lds_acc_base,
                        idx0 * fx.Int32(4),
                        fx.Vector.make_type(scatter_vec, fx.Float32),
                        fx.Float32,
                        align=16,
                    )
                )
                weighted_v8 = fx.Vector.from_elements(
                    [v8[i] * weight for i in range_constexpr(scatter_vec)],
                    fx.Float32,
                )
                pk = weighted_v8.to(fx.BFloat16)
                if const_expr(comb_inp_nbytes >= 1 << 31):
                    # mtpr > 4096: slot * token_nbytes passes the i32 byte range. The
                    # row goes into the 64-bit descriptor base (slot is wave-uniform,
                    # so no waterfall) and the descriptor covers one token row.
                    row_ptr = fx.Int64(peer_base) + fx.Int64(
                        valid.select(slot, fx.Int32(0))
                    ) * fx.Int64(token_nbytes)
                    off = (valid & active).select(
                        n_block_idx * fx.Int32(BN * out_elem_bytes)
                        + col * fx.Int32(out_elem_bytes),
                        fx.Int32(token_nbytes),
                    )
                    output_buf = ptr_buf_tensor(
                        row_ptr,
                        fx.BFloat16,
                        unit_elems=scatter_vec,
                        num_records_bytes=token_nbytes,
                    )
                else:
                    off = (valid & active).select(
                        row_off + col * fx.Int32(out_elem_bytes),
                        fx.Int32(comb_inp_nbytes),
                    )
                    output_buf = ptr_buf_tensor(
                        peer_base,
                        fx.BFloat16,
                        unit_elems=scatter_vec,
                        num_records_bytes=comb_inp_nbytes,
                    )
                buf_copy_store(
                    output_buf,
                    off // fx.Int32(scatter_vec * 2),
                    pk,
                    fx.BFloat16,
                    unit_elems=scatter_vec,
                    cache_modifier=pay_cm,
                )


    # Drain this unit's write-through payload before the CTA moves on; kernel1
    # publishes arrival once per kernel (see the end of k1_body), and
    # that publish relies on every CTA's stores having retired.
    # drain=False: k1_body drains once before each publishing counter instead
    # (vmcnt retires in order on gfx9, so later loads still wait correctly).
    if const_expr(drain):
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    else:
        fx.rocdl.s_waitcnt(lgkmcnt=0)


# fmt: off
# One m-block ticket per N-block plus the done and remote-half done counters.
# Cover the largest supported hidden dimension at the smallest allowed BN.
# The host allocation and the specialization guard use this shared bound.
K1_CLAIM_WORDS = MAX_FUSED_MODEL_DIM // min(GEMM2_BNS) + 2
# Single fused kernel: ready-word poll back-off (s_sleep units) of GEMM2's group waits.
SK_POLL = 32
# Unit of the host's ``resident_ctas`` (= CUs * K1_CTAS_PER_CU); kernel1 runs
# one 8-wave CTA per CU, i.e. resident_ctas // K1_CTAS_PER_CU CTAs.
K1_CTAS_PER_CU = 5
# i32 words the host allocates for the SDMA stage2 plan buffer.
SDMA_PLAN_WORDS_MAX = 1024


def tr_layout(max_tok: int, topk: int) -> dict:
    """Token-ready rail words, byte offsets into a rank's plane_slot_arrived
    plane (per parity), packed at its end; inv and the SDMA chunk counters sit
    at its start.

    cnt[tok]  i32: the rail rank adds -E (rows of tok its node peers compute),
              every peer +1 per finished row; it reaches 0 exactly once.
    q[pos]    i64: non-SDMA ready queue, gen32 << 32 | tok.
              SDMA uses q[tok] as the full compute-ready generation.
              Fixed owners keep their consumed bitmap/cursor in CTA LDS.
    tail/head i32: enqueue / claim counters (separate lines).
    posted[8], rung[8] i32: per QP batches posted / covered by a doorbell.
    req[8]    i64: per QP last flush request.  bdone[b] i32: tokens reduced.
    prog[8]   i64: SDMA landed-row prefix per source rank (gen32 << 32 | end).
    """
    plane = 2 * int(max_tok) * int(topk) * 8
    out, off = {}, 0
    for name, nbytes in (("cnt", max_tok * 4), ("q", max_tok * 8), ("tail", 4), ("head", 4),
                         ("scan", 4), ("state", max_tok * 4),
                         ("posted", 32), ("rung", 32), ("req", 64),
                         ("bdone", (max_tok // 4 + 1) * 4),
                         ("issued", (max_tok // 4 + 1) * 4), ("prog", 64)):
        off = (off + 127) // 128 * 128
        out[name] = off
        off += nbytes
    base = (plane - off) // 256 * 256
    if base < 256 + 2 * int(max_tok) * int(topk) * 4:
        raise ValueError("token-ready words do not fit the arrival plane")
    out = {k: base + v for k, v in out.items()}
    out["base"] = base
    return out


def compile_mega_moe_stage2(*, model_dim: int, inter_dim: int, experts: int, topk: int, npes: int,
    max_tok: int, recv_cap: int, comb_inp_nbytes: int, BN: int, cu_num: int, gpus_per_node: int,
    arrival_delta: int, arrival_delta_step: int, epoch_planes: tuple, a_tile_map_plane: int,
    resident_ctas: int = 0, remote_first: bool = False, local_experts: int = 0,
    tile_group: int = 1, expert_count_plane: int = 0, sdma: bool = False,
    sdma_chunk_tiles: int = 32, sdma_send_rows: int = 0,
    sdma_put_bytes: int = 4 << 20, sdma_arrival_woff: int = 0, sdma_arrival_plane: int = 0,
    sdma_max_chunks: int = 0, gemm2_bm: int = 32, waves: int = 8,
    token_ready: bool = False, a_dtype: str = "fp4",
    buffer_regions: tuple = (), group_sync_tail: int = 0, gemm2_bk: int = 256,
    g2_tail: bool = False, pad_skip: bool = False):
# fmt: on
    """Build the persistent GEMM2 + node push body (stage2 kernel1).

    The body is inlined by the fused stage2 kernel (two-kernel path) and the
    single kernel; it has no standalone launch.  Eight waves: a CTA runs the
    n_block pair (2p, 2p+1) of each m-block it claims, waves 0-3 / 4-7 one
    n_block each over the shared A tile; the tickets are per n_block pair and
    m-blocks are claimed dynamically (a static stride is badly imbalanced).
    Every CTA must be resident from the start (kernel2
    runs on the same CTAs), so the grid is capped by ``resident_ctas``.

    A is the FP4 GMM1 output, stored per physical 32-row tile and read through
    ``a_tile_map`` (sorted tile -> physical tile).  Every output row is
    weighted, cast to BF16 and pushed to the plane-slot inbox of the GPU with
    the owner's local index on this node; the last of the ``hidden / BN``
    CTAs writing a (token, slot) row publishes its arrival flag.

    ``i64_generation`` carries the address of the Stage-1 ``epoch_gate`` word.
    The kernel loads the generation there and selects the parity plane
    itself, so a captured CUDA graph sees a fresh generation/parity on every
    replay.  ``epoch_planes`` are the parity-plane byte sizes of (aq, ascale,
    eids, cumsum, stids, sweights); the host passes parity-0 pointers, a p2p
    table holding both parities back to back, and ``arrival_delta`` for
    parity 0 plus the per-parity step.  ``experts`` is the local expert count:
    Stage1 already stores local expert ids.
    """
    # Unrolled GEMM2 K pipeline (gemm2_pipe) for fp8 and fp4 A, except BM128.
    # Four B stages and three A stages.
    G2_PIPE = int(gemm2_bm) != 128
    G2_BSTAGES = 4
    # W2 prologue before the group-ready wait + claim-ahead fetched in the K loop.
    G2_EARLY = G2_PIPE and os.environ.get("MEGAMOE_INTERNODE_G2_EARLY", "1") != "0"
    BK = int(gemm2_bk)
    if BK != 256:
        raise NotImplementedError(f"gemm2_bk {BK}: GEMM2 K tile 256 only (one E8M0 word per K tile)")
    epoch_planes = tuple(int(v) for v in epoch_planes)
    region_indices = {(stage, name): index for stage, name, index in buffer_regions}
    if a_dtype not in ("fp4", "fp8"):
        raise ValueError("a_dtype must be fp4 or fp8")
    a_pack = 1 if a_dtype == "fp8" else 2
    if len(epoch_planes) != 6:
        raise ValueError("epoch_planes must hold six plane sizes")
    arch = str(get_rocm_arch() or "")
    if not arch.startswith("gfx95"):
        raise RuntimeError(f"MegaMoE stage2 requires CDNA4 (gfx95x), got {arch or 'unknown'}")
    if max_tok <= 0 or max_tok & (max_tok - 1):
        raise ValueError("max_tok must be a power of two")
    if model_dim % BN:
        raise ValueError(f"model_dim must be a multiple of {BN}")
    if inter_dim % BK:
        raise ValueError(f"inter_dim must be a multiple of {BK}")
    if cu_num <= 0:
        raise AssertionError(f"cu_num must be positive, got {cu_num}")
    scatter_vec = 8
    # GEMM2 M tile: GBM = 32*GS rows = GS consecutive 32-row Stage1 tiles of one
    # tile group (same expert, physically adjacent A/A-scale).  Tickets, the
    # remote-first tables, a_tile_map, the SDMA plan and chunks stay in 32-row
    # tiles. Without remote-first, each ticket covers GBM rows. GEMM, row
    # metadata and epilogue use GBM on both paths.
    GBM = int(gemm2_bm)
    GS = GBM // BM
    if GBM % BM or not 1 <= GS <= 4:
        raise ValueError(f"gemm2_bm must be 32, 64, 96 or 128, got {GBM}")
    if GS > 1 and int(tile_group) % GS:
        raise ValueError(f"gemm2_bm {GBM} needs GS | tile_group")

    def _gs(x):
        return x if GS == 1 else x * fx.Int32(GS)
    log2_max_tok = max_tok.bit_length() - 1
    mask_max_tok = max_tok - 1
    N_OUT = model_dim
    aStages = 3 if G2_PIPE else kStages + 1
    KH_TILE_A = BK // a_pack
    # The f32 CShuffle slab and the A stages share one LDS union.
    WAVES = int(waves)
    if WAVES != 8:
        raise ValueError(f"stage2 kernel1 runs 8-wave CTAs, got {WAVES} waves")
    if (model_dim // BN) % 2:
        raise ValueError(f"stage2 kernel1 pairs n_blocks: model_dim/BN = {model_dim // BN} must be even")
    THREADS_K1 = 64 * WAVES
    NPAIR = 2  # n_blocks per CTA unit
    # Epilogue switches (env "0"/"1"; unset = per-TPR default rule).
    # EPI_PITCH: f32 staging row pitch BN + 4 (no 4-way LDS bank conflict, ASM#12).
    # EPI_DRAIN: 1 = drain the scatter stores after every tile (old); 0 = once,
    # before the counters that publish them (ASM#10). SDMA / token_ready keep 1:
    # their per-unit counters and plan rely on the per-tile drain.
    def _epi_switch(name, default):
        v = os.environ.get("MEGAMOE_INTERNODE_" + name)
        return default if v is None or v == "auto" else v != "0"
    EPI_PITCH = _epi_switch("EPI_PITCH", False)
    EPI_DRAIN = _epi_switch("EPI_DRAIN", True) or bool(sdma) or bool(token_ready)
    EPI_P = BN + 4 if EPI_PITCH else BN
    # EPI_1BAR (k2): skip the scatter epilogue's first-pass barrier after
    # gemm2_compute_pipe, which already ends with waitcnt(0) + s_barrier
    # (the ISA had s_barrier; s_waitcnt lgkmcnt(0); s_barrier per unit).
    # Default on: A/B k2_1210b flat at every TPR, one barrier fewer per unit.
    EPI_1BAR = _epi_switch("EPI_1BAR", True)
    # CLR_RLX: the last arriver clears its num_n_blocks+1..2 claim words after one
    # system release fence with relaxed system stores (a release store is that
    # fence + a relaxed store; the trailing fence still orders the clears before
    # the peer arrival publish). 0 = one release store per word: LLVM emits
    # buffer_wbl2 sc0 sc1 + vmcnt(0) per word, ~57 serial round trips in front
    # of the arrival publish.
    CLR_RLX = _epi_switch("CLR_RLX", True)
    compute_lds_bytes = max(NPAIR * GBM * EPI_P * 4, aStages * GBM * KH_TILE_A)
    # A scales in LDS (one DMA per unit, past the A ring, inside the epilogue
    # slab): every K step reads them from LDS instead of a global load per wave.
    G2_AS_LDS = G2_PIPE and os.environ.get("MEGAMOE_INTERNODE_G2_AS_LDS", "1") != "0"
    g2_as_off = aStages * GBM * KH_TILE_A
    if G2_AS_LDS:
        compute_lds_bytes = max(
            compute_lds_bytes, g2_as_off + a2_scale_lds_bytes(GBM, inter_dim, WAVES))
    # W2 non-temporal when an expert's rows (per Stage1 plane with remote-first)
    # mostly fit one GEMM2 m-block: its W2 slice is then read once.
    _w2_nt = os.environ.get("MEGAMOE_INTERNODE_G2_W2_NT", "auto")
    _rows_unit = max_tok * topk / max(1, experts) / (2 if remote_first else 1)
    G2_W2_NT = G2_PIPE and (_w2_nt == "1" or (_w2_nt == "auto" and 1.5 * _rows_unit <= int(gemm2_bm)))
    # A LDS DMA as async copies + asyncmark waits (no volatile LDS probe per K step).
    G2_ASYNC = G2_PIPE and os.environ.get("MEGAMOE_INTERNODE_G2_ASYNC", "1") != "0"
    # GEMM2 K loop: A fragments read G2_ALOOK fragments ahead of their MFMAs
    # (0: all of a step's fragments up front), A read addresses folded into the
    # ds_read offset, and the W2 register stage count.
    # Defaults (A/B g2k_1210b, M4 EP16): ALOOK=2 when GBM >= 64 (without it
    # BM64/96 spill in the K loop; tuned BM64 @t256 -6.6%, BM96 @t512/1024
    # -1..-2%), 0 at BM32 (flat); AFOLD and BSOFF on (flat or better).
    _alook = os.environ.get("MEGAMOE_INTERNODE_G2_ALOOK", "auto")
    G2_ALOOK = (int(_alook) if _alook != "auto" else (2 if int(gemm2_bm) >= 64 else 0)) if G2_PIPE else 0
    G2_AFOLD = G2_PIPE and os.environ.get("MEGAMOE_INTERNODE_G2_AFOLD", "1") != "0"
    G2_BSTAGES = int(os.environ.get("MEGAMOE_INTERNODE_G2_BSTAGES", str(G2_BSTAGES)))
    # W2 loads: wave-uniform offset in soffset, one shared lane voffset VGPR.
    G2_BSOFF = G2_PIPE and os.environ.get("MEGAMOE_INTERNODE_G2_BSOFF", "1") != "0"
    lds_packed_off = compute_lds_bytes
    lds_weight_off = lds_packed_off + GBM * 4
    lds_peer_off = lds_weight_off + GBM * 4
    num_n_blocks_c = model_dim // BN
    NB_CLAIM = num_n_blocks_c // NPAIR  # claim tickets / CTA columns (n_block pairs)
    # kernel2 runs on these CTAs once their GEMM2 work is done, so every CTA
    # must be resident from the start: a CTA still waiting for a slot behind
    # spinning kernel2 CTAs never gets one.
    if resident_ctas <= 0:
        raise ValueError("stage2 kernel1 needs resident_ctas > 0")
    cu_num = min(int(cu_num), max(1, int(resident_ctas) // NB_CLAIM))
    # Each CTA keeps its n_block (pair) column (so its w2 slice stays hot across
    # m-blocks) and claims m-blocks from that column's ticket: m-blocks differ
    # in cost (per-expert row counts). num_n_blocks tickets and a done count sit
    # right after the arrival counts; the last CTA to finish zeroes them.
    ticket_bm = BM if remote_first else GBM
    lds_claim_off = lds_peer_off + npes * 8  # two i32 slots, double-buffered
    # token_ready: words 2..7 of the claim area are the rail hooks' broadcasts.
    TRK = bool(token_ready)
    # Fixed token owners retain one bit per assigned token in private CTA LDS.
    # Use a lower bound on the effective grid (resident_ctas is a capacity
    # scaled by K1_CTAS_PER_CU). Over-allocation also covers non-paired grids.
    TR_OWNER_GRID = max(1, int(resident_ctas) // K1_CTAS_PER_CU - NB_CLAIM + 1)
    TR_OWNER_ROUNDS = _ceil_div(max_tok, TR_OWNER_GRID * WAVES)
    TR_OWNER_WORDS = _ceil_div(TR_OWNER_ROUNDS, 32)
    tr_owner_bytes = (TR_OWNER_WORDS * WAVES + 2) * 4 if TRK else 0
    lds_bytes = lds_claim_off + (64 + tr_owner_bytes if TRK else 16)
    # Remote-first claim: per local expert its local/remote tile counts and
    # the prefix sums that map a ticket to an m-block.
    remote_first = bool(remote_first)
    LE = int(local_experts)
    if remote_first and LE <= 0:
        raise ValueError("remote_first needs local_experts")
    tab_nl = lds_bytes
    tab_nr = tab_nl + 4 * (LE + 1)
    tab_base = tab_nr + 4 * (LE + 1)
    tab_rp = tab_base + 4 * (LE + 1)
    tab_lp = tab_rp + 4 * (LE + 1)
    if remote_first:
        lds_bytes = tab_lp + 4 * (LE + 1)
    # SDMA stage2 (remote-first only): see _sdma_plan / _sdma_post.  Every
    # peer row goes by the copy engine.
    sdma = bool(sdma)
    if sdma and not remote_first:
        raise ValueError("sdma stage2 needs the remote-first kernel")
    SD_CT = int(sdma_chunk_tiles)
    SD_ROWS = int(sdma_send_rows)
    if TRK and not remote_first:
        raise ValueError("token_ready needs the remote-first kernel")
    if TRK and not sdma:
        raise ValueError("token_ready needs the SDMA stage2")
    TRL = tr_layout(max_tok, topk) if TRK else None
    SD_RB = model_dim + model_dim // 32  # one FP8 output row + its E8M0 scales
    SD_CTR_B, SD_SIG_B, SD_INV_B = 128, 136, 256  # bytes into a peer's arrival region
    # Plan CTAs: each lays out a contiguous share of the tickets, the last to
    # finish adds the per-CTA offsets (one CTA alone is too slow at large TPR).
    SD_PLAN_CTAS = 32
    # i32 words of the plan buffer: [0,8) seg_off, [8,16) rbase, [16,24) rows
    # per dest, [24,32) of them by SDMA; i64 at 32: done generation; 40: plan-CTA arrival count;
    # [64, 64+8P) per-CTA row counts; [64+8P, 64+16P) per-CTA offsets.
    SD_W_CNT, SD_W_CTOT = 40, 64
    SD_W_COFF = SD_W_CTOT + 8 * SD_PLAN_CTAS
    SD_PLAN_WORDS = SD_W_COFF + 8 * SD_PLAN_CTAS
    if SD_PLAN_WORDS > SDMA_PLAN_WORDS_MAX:
        raise ValueError("sdma plan words exceed the host buffer")
    SD_CDONE_STRIDE = 32  # i32 words (128 B) between chunk-done counters
    # Chunk-done counters live in the window (the copy engine polls them): in
    # this parity's arrival region, after inv.  All puts are posted right after
    # the plan as engine-side waits + puts, one doorbell per peer.
    SD_PUT_B = int(sdma_put_bytes)
    SD_AWOFF, SD_APLANE, SD_MAXCH = int(sdma_arrival_woff), int(sdma_arrival_plane), int(sdma_max_chunks)
    SD_NODES = int(npes) // int(gpus_per_node)
    SD_CDONE_B = (256 + SD_NODES * max_tok * topk * 4 + 255) // 256 * 256
    if sdma:
        if SD_CT <= 0 or SD_ROWS <= 0:
            raise ValueError("sdma needs sdma_chunk_tiles > 0 and sdma_send_rows > 0")
        if gpus_per_node != 8:
            raise ValueError("sdma stage2 assumes 8 GPUs per node")
        if model_dim % 256 or SD_RB % 8:
            raise ValueError("sdma FP8 rows need hidden % 256 == 0 and 8-byte rows")
        if SD_AWOFF <= 0 or SD_MAXCH <= 0 or SD_PUT_B <= 0:
            raise ValueError("sdma needs the arrival window offset, max chunks and put bytes")
        if TRK and SD_CDONE_B + SD_MAXCH * SD_CDONE_STRIDE * 4 > TRL["base"]:
            raise ValueError("SDMA chunk counters overlap token-ready words")
        if TRK and 2 * max_tok * topk >= (1 << 28):
            raise ValueError("token-ready SDMA row indices exceed 28 bits")
        if SD_CDONE_B + SD_MAXCH * SD_CDONE_STRIDE * 4 > SD_APLANE:
            raise ValueError("sdma chunk counters do not fit the arrival region")
        if SD_CT % GS:
            raise ValueError("sdma chunks must hold whole GEMM2 tile groups")
        lds_bytes = (lds_bytes + 7) // 8 * 8
        lds_rowptr_off = lds_bytes            # GBM i64 row destinations
        lds_splan_off = lds_rowptr_off + GBM * 8  # 32 i32: seg_off, rbase, rows, sdma rows (8 each)
        lds_coff_off = lds_splan_off + 32 * 4     # per plan-CTA offsets, 8 i32 each
        lds_bytes = lds_coff_off + SD_PLAN_CTAS * 8 * 4
        # The plan's scratch reuses the GEMM LDS union (it runs before the
        # CTA's first unit): per-thread totals, per-group sums, dest totals.
        # One thread per ticket range, groups of 8 threads (THREADS_K1 // 8).
        SP_TOT, SP_GS = 0, THREADS_K1 * 8 * 4
        SP_SUM = SP_GS + (THREADS_K1 // 8) * 8 * 4
        SP_LAST, SP_RUN = 255, 192  # i32 slots in SP_GS: "last plan CTA", per-peer run start
        if SP_SUM + 8 * 4 > compute_lds_bytes:
            raise ValueError("sdma plan scratch does not fit the GEMM LDS union")
    # GEMM2 unit scheduling switches (G2_EARLY path, no SDMA / token_ready).
    #   G2_HEAD: unit start issues the a_tile_map and expert-id loads together
    #     (the expert id is passed into gemm2_compute_pipe), remote-first maps a
    #     ticket through an LDS table built once per CTA instead of a binary
    #     search, and the row metadata loaded after the A prologue is stored to
    #     LDS after the K loop's closing drain instead of right away (that store
    #     waited for every prologue load).
    #   G2_FAST: the next unit (claimed ahead during the K loop) is resolved
    #     during this unit's epilogue: its m-block, A row, expert id and Stage1
    #     group-ready word are loaded there, so the next unit starts its W2
    #     prologue at once and, with its group ready, skips the ready poll and
    #     its barrier. Each wave checks the group itself (no CTA barrier).
    #   G2_STEAL=S: a CTA whose n-block-pair column has no m-block left takes
    #     m-blocks from the next S columns (the last phase only on remote-first).
    # All three default off at every TPR: M4 EP16 A/B (TPR 64..1024) within
    # noise. ktrace: G2_FAST cuts the per-CTA group wait 5-7x but the unit time
    # stays (the K loop waits for the same W2 bytes; GEMM2 is fetch-bound).
    _g2_new_ok = G2_EARLY and not sdma and not TRK

    def _g2_env(name, auto):
        v = os.environ.get(f"MEGAMOE_INTERNODE_{name}", "auto")
        return int(auto) if v == "auto" else int(v)

    G2_HEAD = _g2_new_ok and bool(_g2_env("G2_HEAD", 0))
    G2_FAST = _g2_new_ok and bool(_g2_env("G2_FAST", 0))
    G2_STEAL = _g2_env("G2_STEAL", 0) if _g2_new_ok else 0
    G2_STEAL = max(0, min(int(G2_STEAL), NB_CLAIM - 1))
    G2_NEW = G2_HEAD or G2_FAST or G2_STEAL > 0
    # G2_1LOOP: remote-first runs its three ticket phases (remote units, local
    # units while probing for the remote half, local units) as one loop over a
    # uniform phase word, so the unit body (GEMM2 K loop + epilogue) is emitted
    # once instead of three times (t1024: 3 x ~1.6k-line K loops). Same order
    # of units, publishes, probes and boundary hook as the three loops.
    G2_1LOOP = (remote_first and G2_EARLY and not sdma and not TRK and not G2_NEW
                and bool(_g2_env("G2_1LOOP", 0)))
    # G2_TAIL (g2_tail, host decision select_gemm2_tail): the last G2_TAIL_R
    # m-blocks of every column run as half units (one n_block, 8 waves x 16
    # columns; gemm2_compute_pipe n_split, bitwise the paired results), so the
    # last round is cut in half-unit quanta; a CTA whose column is done then
    # takes the half units of up to G2_TAIL_S neighbour columns (+1, -1, +2,
    # ...: mostly the same XCD, so their W2 slice is in its L2) once those
    # columns are in their tail. Trace model (seal_kt1): own-column halves alone
    # ~1.5 us at t64-512 (24 units on 9 CTAs: 2.67 rounds -> 5.33 half rounds,
    # same last quantum), with neighbour halves 7-17 us. R = CTAs per column.
    G2_TAIL = bool(g2_tail)
    if G2_TAIL and not (G2_EARLY and not sdma and not TRK and not G2_NEW
                        and not G2_1LOOP and BN == 128):
        raise ValueError("g2_tail needs gemm2_bn 128 and the xGMI G2_EARLY path "
                         "without G2_HEAD/FAST/STEAL/1LOOP")
    G2_TAIL_R = max(1, (int(resident_ctas) // K1_CTAS_PER_CU) // NB_CLAIM)
    G2_TAIL_S = min(3, NB_CLAIM - 1)
    # PAD_SKIP (unsplit path, tile_group > 1): Stage1's sealer stores the number
    # of 32-row tiles of a tile group that hold real rows (0..G) in bits 28-29
    # of the group's first tile_src_of_dst entry. GEMM2 reads it with the A tile
    # map it loads anyway: a unit without real rows is dropped before its
    # group-ready wait, a unit with only its first 32-row tile real runs the
    # BM32 body (W2 is fetched once either way; the BM32 K loop and epilogue
    # skip the padding MFMAs). Must match Stage1's PAD_SKIP: the operator
    # passes one pad_skip (select_pad_skip) to both kernels.
    PAD_SKIP_MAP = bool(pad_skip) and int(tile_group) > 1 and not remote_first
    if PAD_SKIP_MAP and (G2_NEW or not G2_PIPE or not G2_EARLY):
        raise ValueError("pad_skip needs the G2_EARLY pipe without G2_HEAD/FAST/STEAL")
    PAD_SKIP_BM32 = PAD_SKIP_MAP and GS > 1
    PSK_SHIFT = 28
    if G2_TAIL and PAD_SKIP_MAP:
        raise ValueError("g2_tail does not resolve pad_skip tile tags (select_gemm2_tail)")
    # Remote-first ticket -> m-block table: an upper bound on the tickets
    # (rows <= recv_cap * topk, each of the 2 LE segments pads < tile_group tiles).
    TMAP_N = _ceil_div(int(recv_cap) * int(topk), BM) + 2 * LE * max(1, int(tile_group))
    G2_TMAP = remote_first and (G2_HEAD or G2_FAST) and TMAP_N * 4 <= 32 * 1024
    tab_map = lds_bytes
    if G2_TMAP:
        lds_bytes = tab_map + 4 * TMAP_N
    SEARCH_STEPS = []
    _st = 1
    while _st * 2 < max(LE, 1):
        _st *= 2
    while _st >= 1:
        SEARCH_STEPS.append(_st)
        _st //= 2
    if lds_bytes > 160 * 1024:
        raise ValueError(f"Stage2 LDS use {lds_bytes} exceeds 160 KiB")
    # One 8-wave CTA per CU (resident_ctas counts K1_CTAS_PER_CU slots per CU).
    res_eff = int(resident_ctas) // K1_CTAS_PER_CU
    cu_num = min(int(cu_num), max(1, res_eff // NB_CLAIM))
    # Past the 32-bit buffer-resource range the push addresses one token row
    # per descriptor (see p2p_scatter_epilog), so only a row must fit.
    if not 0 < comb_inp_nbytes or not model_dim * 2 < _BUFFER_OFFSET_ABI_BYTES:
        raise ValueError("MegaMoE stage2 P2P row exceeds the 32-bit buffer-resource ABI")

    @fx.struct
    class SharedStorage:
        buf: fx.Array[Int8, lds_bytes, 16]

    claim_word = 0  # arg_arrival_count holds only kernel1's K1_CLAIM_WORDS words
    # Only resident CTAs claim, so none launches after the tickets run out
    # just to bump the same two atomics.
    ctas_per_nb = min(cu_num, max(1, res_eff // NB_CLAIM))
    # One CTA per CU, all of them: kernel2 (and in the single kernel Stage1)
    # runs on the same grid.  Tickets are dynamic, so a column may get one
    # CTA more than another.
    grid_ctas = max(ctas_per_nb * NB_CLAIM, res_eff)
    # n-block tickets, the done count, and (remote-first) the remote-half count.
    if num_n_blocks_c + 2 > K1_CLAIM_WORDS:
        raise ValueError(f"k1 needs {num_n_blocks_c + 2} claim words, has {K1_CLAIM_WORDS}")
    # SDMA: the last CTA only drives the copy engine and the one before it
    # plans the send layout before joining GEMM2; only GEMM CTAs count done.
    # SDMA: the last SD_PLAN_CTAS CTAs plan the send layout, then join GEMM2.
    SD_PLAN_BX = grid_ctas - SD_PLAN_CTAS
    n_workers = grid_ctas
    if sdma and grid_ctas < SD_PLAN_CTAS + 1:
        raise ValueError("sdma stage2 grid too small for its plan and comm CTAs")
    # SDMA chunks: each half (remote, then local) is cut into SD_CT-ticket chunks.

    kernel_name = (
        f"megamoe_k1_t{GBM}x{BN}x{BK}_cu{cu_num}"
        + ("_a8w4" if a_dtype == "fp8" else "")
        + f"_dynp{ctas_per_nb}_w{WAVES}"
        + (f"_rf{LE}g{int(tile_group)}" if remote_first else "")
        + (f"_sd{SD_CT}r{SD_ROWS}p{SD_PUT_B >> 10}" if sdma else "")
        + ("_trpub" if TRK else "")
        + (f"_g2p{G2_BSTAGES}a{aStages}" if G2_PIPE else "")
        + ("s" if G2_AS_LDS else "")
        + ("n" if G2_W2_NT else "")
        + ("y" if G2_ASYNC else "")
        + ("_gh" if G2_HEAD else "")
        + ("_gf" if G2_FAST else "")
        + (f"_gt{G2_STEAL}" if G2_STEAL else "")
        + (f"l{G2_ALOOK}" if G2_ALOOK else "")
        + ("f" if G2_AFOLD else "")
        + ("o" if G2_BSOFF else "")
        + ("_ep4" if EPI_PITCH else "")
        + ("" if EPI_DRAIN else "_edp")
        + ("_clr" if CLR_RLX else "")
        + ("_g1l" if G2_1LOOP else "")
        + (f"_tl{G2_TAIL_R}s{G2_TAIL_S}" if G2_TAIL else "")
        + ("_e1b" if G2_PIPE and EPI_1BAR else "")
        + ("_psk" if PAD_SKIP_MAP else "")
        + "_xcc"
        + "_de_" + "_".join(str(v) for v in epoch_planes)
        # Symbols cannot contain '-'; encode negative strides with an m prefix.
        + f"_ad{'m' if arrival_delta_step < 0 else ''}{abs(arrival_delta_step)}"
        + f"_atm{int(a_tile_map_plane)}"
        + ("_c1" if buffer_regions else "")

    )

    # The body is a device function: the fused stage2 kernel and the single
    # kernel inline it with their own block index.
    # fmt: off
    @flyc.jit
    def k1_body(arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
        arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
        arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
        i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
        i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32, bx_i32: fx.Int32,
        arg_expert_count=None, boundary_hook=None, dev_comm=None, arg_sd_send=None,
        arg_sd_tb=None, arg_sd_plan=None, arg_sd_cdone=None, arena_win=None, arena_ptr=None,
        lds_ptr=None, grp_sync=None, boundary_probe=None, arg_tr_mcnt=None,
        unit_hook=None, tail_hook=None, arg_tr_sdprog=None, gen_value=None, plan_ctx=None):
    # fmt: on
        # grp_sync (single fused kernel): (window offset of Stage1's per-group
        # h1 ready words, their parity plane, Stage1 tile group); each unit
        # waits for its physical group's GMM1 before loading A.
        tx_i32 = fx.thread_idx.x


        lane = tx_i32 % fx.Int32(64)
        wave = rocdl.readfirstlane(T.i32, tx_i32 // fx.Int32(64))

        # Stage1 wrote epoch_gate earlier on this stream; the kernel boundary provides
        # visibility, so use a relaxed agent-scope load. A system acquire adds
        # buffer_inv at every CTA entry, disrupting GEMM2's L2 weight reuse.
        if const_expr(gen_value is None):
            i64_generation = fx.Int64(rocdl.readfirstlane(
                T.i64,
                fx.Int64(comm.load_i64_global_agent_relaxed(i64_generation)).ir_value()))
        else:
            # Single fused kernel: Stage1 handed the generation over in registers.
            i64_generation = gen_value
        _par = i64_generation & fx.Int64(1)
        arg_aq = arg_aq + _par * fx.Int64(epoch_planes[0])
        arg_ascale = arg_ascale + _par * fx.Int64(epoch_planes[1])
        arg_eids = arg_eids + _par * fx.Int64(epoch_planes[2])
        arg_cumsum = arg_cumsum + _par * fx.Int64(epoch_planes[3])
        arg_stids = arg_stids + _par * fx.Int64(epoch_planes[4])
        arg_sweights = arg_sweights + _par * fx.Int64(epoch_planes[5])
        arg_a_tile_map = arg_a_tile_map + _par * fx.Int64(a_tile_map_plane)
        arrival_delta_rt = fx.Int64(arrival_delta) + _par * fx.Int64(
            arrival_delta_step)
        p2p_shift = fx.Int32(_par) * fx.Int32(npes)

        if const_expr(lds_ptr is None):
            lds_base_i32 = fx.Int32(fx.ptrtoint(fx.SharedAllocator().allocate(SharedStorage).peek().buf.ptr))
        else:
            # Single fused kernel: one LDS allocation shared with Stage1.
            lds_base_i32 = fx.Int32(fx.ptrtoint(lds_ptr))

        num_n_blocks = fx.Int32(i32_hidden) // fx.Int32(BN)
        k_bytes = fx.Int32(i32_inter) // fx.Int32(a_pack)
        # kernel-invariant scatter resources + peer-base table (loaded into registers once).
        stids_buf = ptr_buf_tensor(arg_stids, fx.Int32)
        sweights_buf = ptr_buf_tensor(arg_sweights, fx.Float32)
        p2p_table = ptr_buf_tensor(arg_p2p_comb_inp, fx.Int64)
        if tx_i32 < fx.Int32(npes):
            peer_base = p2p_table[tx_i32 + p2p_shift]
            fx.ptr_store(
                peer_base,
                lds_typed_ptr(
                    fx.Int32(lds_peer_off) + tx_i32 * fx.Int32(8),
                    T.i64,
                    align=8,
                ),
            )

        def issue_all_a_loads(m_row0):
            # With G2_PIPE, gemm2_compute_pipe issues its own scoped A DMA.
            # Otherwise GBM is 128, so all eight waves share the A tile.
            if const_expr(not G2_PIPE):
                for slot in range_constexpr(kStages):
                    issue_a_load_lds_dt(arg_aq, lds_base_i32, slot, slot, m_row0, wave, lane,
                        KH_TILE_A, k_bytes, BM=GBM, NW=WAVES, a_dtype=a_dtype)

        # a_tile_map maps sorted 32-row tile t to its physical A(h1) tile.
        # Only A/A-scale use this indirection; expert IDs, srcmap, and output positions
        # still use sorted row indices.
        a_map_buf = ptr_buf_tensor(arg_a_tile_map, fx.Int32)
        if const_expr(sdma):
            sd_tb_buf = ptr_buf_tensor(arg_sd_tb, fx.Int32)
            sd_arrival_ptr = fx.Int64(arena_ptr) + fx.Int64(SD_AWOFF) + _par * fx.Int64(SD_APLANE)
            sd_arrival_win = arena_win
            sd_arrival_off = fx.Int64(SD_AWOFF) + _par * fx.Int64(SD_APLANE)
            if const_expr(bool(buffer_regions)):
                sd_arrival_ptr = region_local_address(
                    arena_ptr, region_indices[2, "plane_slot_arrived"], _par)
                sd_arrival_win, sd_arrival_off = region_window_address(
                    arena_ptr, region_indices[2, "plane_slot_arrived"], _par)

        def _sdma_row_target(packed, ticket):
            # Lanes 0..BM-1 of wave 0, one row each: where this row goes.  Rows
            # for dest p are numbered within the tile in row order (ballot), so
            # the plan's per-(tile, dest) prefix plus that rank is the row's
            # place in p's landing area and, for a peer, in our send buffer.
            packed = fx.Int32(packed)
            t24 = packed & fx.Int32(0x00FFFFFF)
            s = packed.shrui(fx.Int32(24)) & fx.Int32(0xFF)
            owner = t24 >> fx.Int32(log2_max_tok)
            valid = (t24 < fx.Int32(recv_cap)) & (s < fx.Int32(topk)) & (owner < fx.Int32(npes))
            dpe = valid.select(owner & fx.Int32(gpus_per_node - 1), fx.Int32(0))
            slot = (((owner // fx.Int32(gpus_per_node)) * fx.Int32(1 << log2_max_tok)
                     + (t24 & fx.Int32(mask_max_tok))) * fx.Int32(topk) + s)
            rank = fx.Int32(0)
            upper = lane >= fx.Int32(32)  # lanes 32..63 hold the next 32-row subtile
            for _q in range_constexpr(gpus_per_node):
                pred = valid & (dpe == fx.Int32(_q))
                bal = fx.Int64(rocdl.ballot(T.i64, pred.ir_value()))
                below = fx.Int32(rocdl.mbcnt_lo(
                    T.i32, fx.Int32(bal).ir_value(), fx.Int32(0).ir_value()))
                if const_expr(GS > 1):
                    below_hi = fx.Int32(rocdl.mbcnt_hi(
                        T.i32, fx.Int32(bal >> fx.Int64(32)).ir_value(), fx.Int32(0).ir_value()))
                    below = upper.select(below_hi, below)
                rank = pred.select(below, rank)
            if const_expr(GS > 1):
                ticket = ticket + tx_i32 // fx.Int32(BM)
            tb = _sd_gtb(ticket, dpe)
            seg = fx.Int32(fx.ptr_load(lds_typed_ptr(
                fx.Int32(lds_splan_off) + dpe * fx.Int32(4), T.i32, align=4)))
            rbase = fx.Int32(fx.ptr_load(lds_typed_ptr(
                fx.Int32(lds_splan_off + 32) + dpe * fx.Int32(4), T.i32, align=4)))
            peer = fx.Int64(fx.ptr_load(lds_typed_ptr(
                fx.Int32(lds_peer_off) + dpe * fx.Int32(8), T.i64, align=8)))
            land = rbase + tb + rank
            srow = seg + tb + rank
            sd_cap = fx.Int32(fx.ptr_load(lds_typed_ptr(
                fx.Int32(lds_splan_off + 96) + dpe * fx.Int32(4), T.i32, align=4)))
            to_send = ((dpe != fx.Int32(i32_local_rank)) & (tb + rank < sd_cap)
                       & (srow < fx.Int32(SD_ROWS)))
            rowptr = to_send.select(
                fx.Int64(arg_sd_send) + fx.Int64(srow) * fx.Int64(SD_RB),
                peer + fx.Int64(land) * fx.Int64(SD_RB))
            fx.ptr_store(valid.select(rowptr, fx.Int64(0)), lds_typed_ptr(
                fx.Int32(lds_rowptr_off) + tx_i32 * fx.Int32(8), T.i64, align=8))
            if valid:
                # inv: the peer's (plane, token, slot) -> landing row.  Visible
                # with the arrival flags, which follow every CTA's drained stores.
                comm.store_i32_global_system_relaxed(
                    peer + arrival_delta_rt + fx.Int64(SD_INV_B)
                    + fx.Int64(slot) * fx.Int64(4),
                    (land | (fx.Int32(i32_local_rank) << fx.Int32(28))
                     | to_send.select(fx.Int32(-2147483648), fx.Int32(0)))
                    if TRK else land)

        def run_unit_new(unit_bx, a_row, slot, tptr, e_u, g_u, pre_box):
            # G2_NEW unit (G2_EARLY pipe): see G2_HEAD / G2_FAST. tptr: the
            # ticket word of the column this unit came from (G2_STEAL moves it).
            # pre_box (G2_FAST) receives the next unit's resolved state.
            nxt_box = []
            meta_box = []

            def _ready():
                if const_expr(G2_FAST):
                    _wave_wait_group(a_row, g_u)
                else:
                    wait_group(a_row)
                if const_expr(G2_HEAD):
                    return lambda: meta_box.extend(_unit_meta_load(a_row))
                return lambda: _unit_meta(a_row, None)

            def _tail():
                nxt = fx.Int32(0)
                if tx_i32 == fx.Int32(0):
                    nxt = comm.atomic_add_agent_deferred(tptr, fx.Int32(1))
                nxt_box.append(nxt)

            def _done():
                if tx_i32 == fx.Int32(0):
                    fx.ptr_store(
                        nxt_box[0],
                        lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32, align=4),
                    )
                if const_expr(G2_HEAD):
                    _unit_meta_store(a_row, meta_box[0], meta_box[1])

            issued = []

            def _mid():
                # After the close barrier: the next ticket is in LDS.
                issued.extend(_g2_prefetch_issue(slot))

            def _end():
                pre_box.extend(_g2_prefetch_finish(*issued))

            _run_unit_body(unit_bx, a_row, ready_fn=_ready, tail_fn=_tail, done_fn=_done,
                           e_val=e_u, mid_fn=_mid if G2_FAST else None,
                           end_fn=_end if G2_FAST else None)

        def run_unit(unit_bx, m_block_idx, a_row, ticket=None, slot=None, tptr=None, n_split=False,
                     bm=GBM):
            # bm < GBM (PAD_SKIP): unit_bx is in bm-row m-blocks (the unit's first
            # 32-row tile), only its first bm rows are computed and scattered.
            # trace: the unit range covers meta + K loop + epilogue (popped at _run_unit_body's end)
            # tptr: the column's ticket word for the claim-ahead (G2_TAIL steals);
            # n_split: a G2_TAIL half unit (one n_block over all 8 waves).
            if const_expr(tptr is None):
                tptr = ticket_ptr
            ktrace.range_push("S2 G2 unit", m_block_idx)
            if const_expr(slot is None):
                _unit_meta(a_row, ticket)
                _run_unit_body(unit_bx, a_row)
                return
            # G2_EARLY: the W2 prologue is issued before the group-ready wait
            # (inside gemm2_compute_pipe), and the next ticket is fetched
            # during the K loop and parked in LDS slot ``slot`` after its drain.
            nxt_box = []

            def _ready():
                wait_group(a_row)
                # Row metadata after the A prologue: its LDS stores wait on its loads.
                return lambda: _unit_meta(a_row, ticket, rows=bm)

            def _tail():
                nxt = fx.Int32(0)
                if tx_i32 == fx.Int32(0):
                    nxt = comm.atomic_add_agent_deferred(tptr, fx.Int32(1))
                nxt_box.append(nxt)

            def _done():
                # After gemm2_compute_pipe's closing vmcnt(0): no extra wait for the ticket.
                if tx_i32 == fx.Int32(0):
                    fx.ptr_store(
                        nxt_box[0],
                        lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32, align=4),
                    )

            _run_unit_body(unit_bx, a_row, ready_fn=_ready, tail_fn=_tail, done_fn=_done,
                           n_split=n_split, bm=bm)

        def _unit_meta(a_row, ticket, rows=GBM):
            # Row metadata (source token/slot, weight) sits at the A row's
            # physical arena row: the GBM rows of a unit are GS consecutive
            # 32-row tiles of one tile group, physically adjacent like A.
            if tx_i32 < fx.Int32(rows):
                sorted_pos = a_row + tx_i32
                # Opaque zero (a_row >= 0): keeps the LDS addresses per unit, not hoisted+spilled.
                mrow4 = (tx_i32 + (a_row < fx.Int32(0)).select(a_row, fx.Int32(0))) * fx.Int32(4)
                packed = stids_buf[sorted_pos]
                weight = sweights_buf[sorted_pos]
                fx.ptr_store(
                    packed,
                    lds_typed_ptr(
                        fx.Int32(lds_packed_off) + mrow4,
                        T.i32,
                        align=4,
                    ),
                )
                fx.ptr_store(
                    weight,
                    lds_typed_ptr(
                        fx.Int32(lds_weight_off) + mrow4,
                        T.f32,
                        align=4,
                    ),
                )
                if const_expr(sdma):
                    _sdma_row_target(packed, ticket)

        def _unit_meta_load(a_row):
            # G2_HEAD: every thread loads its row's metadata (lanes past GBM
            # wrap around, same lines); _unit_meta_store keeps rows < GBM.
            sorted_pos = a_row + tx_i32 % fx.Int32(GBM)
            return [stids_buf[sorted_pos], sweights_buf[sorted_pos]]

        def _unit_meta_store(a_row, packed, weight):
            if tx_i32 < fx.Int32(GBM):
                mrow4 = (tx_i32 + (a_row < fx.Int32(0)).select(a_row, fx.Int32(0))) * fx.Int32(4)
                fx.ptr_store(packed, lds_typed_ptr(fx.Int32(lds_packed_off) + mrow4, T.i32, align=4))
                fx.ptr_store(weight, lds_typed_ptr(fx.Int32(lds_weight_off) + mrow4, T.f32, align=4))

        def _run_unit_body(unit_bx, a_row, ready_fn=None, tail_fn=None, done_fn=None,
                           e_val=None, mid_fn=None, end_fn=None, n_split=False, bm=GBM):
            if const_expr(not n_split):
                unit_bx = unit_bx + wave // fx.Int32(4)  # waves 4-7: the pair's second n_block
            # bm < GBM (PAD_SKIP): unit_bx counts bm-row m-blocks of the sorted view, so
            # the expert id index is the m-block itself (eids_stride 1); A_LOOK follows
            # the auto rule of a bm-row table entry (0 at BM32, as the BM32 base).
            u_bm = int(bm)
            u_stride = GS if u_bm == GBM else 1
            u_alook = G2_ALOOK if u_bm == GBM else (
                G2_ALOOK if _alook != "auto" else (2 if u_bm >= 64 else 0))
            # fmt: off
            ktrace.range_push("S2 G2 kloop")
            if const_expr(G2_PIPE):
                accm_vecs, _m_row, n_block_idx, _n_out_rt = gemm2_compute_pipe(lds_base_i32, arg_ascale,
                    arg_bq, arg_bscale, arg_eids, arg_aq, i32_max_m_blocks, unit_bx, lane, wave, i32_inter,
                    i32_hidden, BM=u_bm, BN=BN, BK=BK, INTER_MAX=inter_dim, aStages=aStages,
                    explicit_a_row=a_row, eids_stride=u_stride, NW=WAVES, a_dtype=a_dtype, b_stages=G2_BSTAGES,
                    ready_fn=ready_fn, tail_fn=tail_fn, done_fn=done_fn,
                    as_lds_off=g2_as_off if G2_AS_LDS else None, w2_nt=G2_W2_NT,
                    async_a=G2_ASYNC, e_val=e_val, a_look=u_alook, a_fold=G2_AFOLD,
                    b_soff=G2_BSOFF, n_split=n_split)
                if const_expr(mid_fn is not None):
                    mid_fn()
            else:
                accm_vecs, _m_row, n_block_idx, _n_out_rt = gemm2_compute_v2(lds_base_i32, arg_ascale, arg_bq,
                    arg_bscale, arg_eids, arg_aq, i32_max_m_blocks, unit_bx, lane, wave, i32_inter, i32_hidden,
                    BM=GBM, BN=BN, BK=BK, INTER_MAX=inter_dim, aStages=aStages, explicit_a_row=a_row,
                    eids_stride=GS, NW=WAVES, a_dtype=a_dtype)
            ktrace.range_pop()
            ktrace.range_push("S2 G2 epi", n_block_idx)
            p2p_scatter_epilog(lds_base_i32, accm_vecs,
                n_block_idx, wave, lane, NW=WAVES, N_OUT=N_OUT,
                BM=u_bm, BN=BN, npes=npes, topk=topk,
                log2_max_tok=log2_max_tok, mask_max_tok=mask_max_tok, recv_cap=recv_cap,
                comb_inp_nbytes=comb_inp_nbytes, lds_packed_off=lds_packed_off,
                lds_weight_off=lds_weight_off, lds_peer_off=lds_peer_off, scatter_vec=scatter_vec,
                gpus_per_node=gpus_per_node, lds_rowptr_off=lds_rowptr_off if sdma else None,
                pitch=EPI_P, drain=EPI_DRAIN, synced=G2_PIPE and EPI_1BAR, n_split=n_split)
            ktrace.range_pop()
            ktrace.range_pop()
            # fmt: on
            if const_expr(end_fn is not None):
                end_fn()

        if const_expr(grp_sync is not None):
            gs_ready = arena_ptr + fx.Int64(grp_sync[0]) + _par * fx.Int64(grp_sync[1])
            if const_expr(bool(buffer_regions)):
                gs_ready = region_local_address(arena_ptr, region_indices[1, "h1_grp_sync"], _par) + fx.Int64(group_sync_tail)
            gs_gen = fx.Int32(i64_generation)

        def wait_group(a_row):
            # The unit's GBM rows lie in one Stage1 tile group (GS | tile_group).
            if const_expr(grp_sync is not None):
                ktrace.range_push("wait:s2 g1 group", a_row)
                if tx_i32 == fx.Int32(0):
                    gaddr = gs_ready + fx.Int64(a_row // fx.Int32(32 * int(grp_sync[2]))) * fx.Int64(4)
                    gv = fx.Int32(comm.load_i32_global_system_relaxed(gaddr))
                    while gv != gs_gen:
                        fx.rocdl.s_sleep(SK_POLL)
                        gv = fx.Int32(comm.load_i32_global_system_relaxed(gaddr))
                fx.barrier()
                ktrace.range_pop()

        def _group_word(a_row):
            return gs_ready + fx.Int64(a_row // fx.Int32(32 * int(grp_sync[2]))) * fx.Int64(4)

        def _wave_wait_group(a_row, g_pre):
            # G2_FAST: each wave checks the unit's group itself (g_pre: the
            # word as loaded during the previous unit's epilogue, or a value
            # != gs_gen), so no CTA barrier is needed; a wave issues its A DMA
            # only after it saw the group ready (as thread 0 did before).
            if const_expr(grp_sync is not None):
                gaddr = _group_word(a_row)
                gv = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(g_pre).ir_value()))
                while gv != gs_gen:
                    gv = fx.Int32(rocdl.readfirstlane(
                        T.i32, fx.Int32(comm.load_i32_global_system_relaxed(gaddr)).ir_value()))
                    if gv != gs_gen:
                        fx.rocdl.s_sleep(SK_POLL)

        def _g2_not_ready():
            # A group word value that is never the current generation.
            if const_expr(grp_sync is not None):
                return gs_gen + fx.Int32(1)
            return fx.Int32(0)

        eids_buf = ptr_buf_tensor(arg_eids, fx.Int32)

        def _g2_amap_eidx(m_block):
            # (a_tile_map index, eids index) of m-block m_block (remote-first:
            # a 32-row Stage1 tile; plain: a GBM-row GEMM2 m-block).
            if const_expr(remote_first):
                return m_block, ((m_block // fx.Int32(GS)) * fx.Int32(GS) if GS > 1 else m_block)
            return _gs(m_block), _gs(m_block)

        def _g2_resolve_now(t):
            # (m-block, A row, expert id, group word) of ticket t (< total), with
            # the a_tile_map and expert-id loads issued together. A ticket past
            # the end resolves as ticket 0 (in bounds, never run).
            t = (t < total_m_blocks).select(t, fx.Int32(0))
            m_block = _g2_tmap(t) if remote_first else t
            ai, ei = _g2_amap_eidx(m_block)
            am = a_map_buf[ai]
            ev = eids_buf[ei]
            a_row = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(am).ir_value())) * fx.Int32(BM)
            e_u = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(ev).ir_value()))
            return m_block, a_row, e_u, _g2_not_ready()

        def _g2_prefetch_issue(slot):
            # G2_FAST, right after the K loop's close barrier: the next ticket
            # (parked in LDS slot by thread 0) -> its m-block; issue its
            # a_tile_map and expert-id loads. Not waited for here: they land
            # during the epilogue.
            t_n = _tk(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32,
                              align=4)).ir_value())))
            t_c = (t_n < total_m_blocks).select(t_n, fx.Int32(0))
            m_n = _g2_tmap(t_c) if remote_first else t_c
            ai, ei = _g2_amap_eidx(m_n)
            return [m_n, a_map_buf[ai], eids_buf[ei]]

        def _g2_prefetch_finish(m_n, am, ev):
            # After the epilogue: the A row (its load is long done) and the
            # group word load, consumed by the next unit after its W2 prologue.
            a_row_n = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(am).ir_value())) * fx.Int32(BM)
            g_n = fx.Int32(0)
            if const_expr(grp_sync is not None):
                g_n = fx.Int32(comm.load_i32_global_system_relaxed(_group_word(a_row_n)))
            return [m_n, a_row_n, fx.Int32(ev), g_n]

        cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
        # Remote-first maps tickets in 32-row Stage1 tiles. The plain path
        # indexes contiguous GEMM2 units, each spanning GS Stage1 tiles.
        total_m_blocks = (cumsum0 + fx.Int32(ticket_bm - 1)) // fx.Int32(ticket_bm)

        claim_ptr = arg_arrival_count + fx.Int64(claim_word * 4)
        # XCD-major columns: workgroups go round-robin over the XCDs (XCD =
        # bx % 8), so number the CTAs XCD by XCD and cut that order into
        # NB_CLAIM runs. A column's CTAs then share one or two L2s, and the
        # m-blocks they take together (adjacent, mostly one expert) read its W2
        # slice from HBM once instead of once per XCD.
        xc_grid = fx.Int32(gpu.grid_dim.x)
        xc_flat = (bx_i32 % fx.Int32(NUM_XCD)) * (xc_grid // fx.Int32(NUM_XCD)) + bx_i32 // fx.Int32(NUM_XCD)
        # Grids that are not a multiple of NUM_XCD keep the plain columns.
        xc_ok = (xc_grid % fx.Int32(NUM_XCD)) == fx.Int32(0)
        dyn_n_block = xc_ok.select((xc_flat * fx.Int32(NB_CLAIM)) // xc_grid,
                                   bx_i32 % fx.Int32(NB_CLAIM))
        dyn_n0 = dyn_n_block * fx.Int32(NPAIR)  # its first n_block
        ticket_ptr = claim_ptr + fx.Int64(dyn_n_block) * fx.Int64(4)

        def claim(tptr=None):
            # Thread 0 takes the next m-block of this CTA's n_block; the CTA
            # reads it back from LDS.
            if const_expr(tptr is None):
                tptr = ticket_ptr
            if tx_i32 == fx.Int32(0):
                fx.ptr_store(
                    fx.Int32(comm.atomic_add_agent(tptr, fx.Int32(1))),
                    lds_typed_ptr(fx.Int32(lds_claim_off), T.i32, align=4),
                )
            fx.barrier()
            got = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                lds_typed_ptr(fx.Int32(lds_claim_off), T.i32, align=4)).ir_value()))
            fx.barrier()
            return got

        def _tk(x):
            # A claim word -> ticket (remote-first tickets count 32-row tiles).
            return _gs(x) if remote_first else x

        def _g2_first(t):
            # State carried into the unit of ticket t (G2_FAST: resolved now).
            if const_expr(G2_FAST):
                return _g2_resolve_now(t)
            return fx.Int32(0), fx.Int32(0), fx.Int32(0), fx.Int32(0)

        def _g2_new_step(t, slot, m_c, ar_c, e_c, g_c, col):
            # One G2_NEW unit at ticket t of column col; returns the next
            # (ticket, slot, carried state).
            if const_expr(G2_FAST):
                m_block = m_c
                a_row = ar_c
                e_u = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(e_c).ir_value()))
                g_u = g_c
            else:
                m_block, a_row, e_u, g_u = _g2_resolve_now(t)
            ub = m_block // fx.Int32(GS) if (remote_first and GS > 1) else m_block
            tptr = claim_ptr + fx.Int64(col) * fx.Int64(4)
            pre = []
            run_unit_new(ub * num_n_blocks + col * fx.Int32(NPAIR), a_row, slot, tptr,
                         e_u, g_u, pre)
            fx.barrier()  # epilog LDS reads vs next A-load; also publishes the slot
            t_n = _tk(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32,
                              align=4)).ir_value())))
            if const_expr(G2_FAST):
                return t_n, fx.Int32(1) - slot, pre[0], pre[1], pre[2], pre[3]
            return t_n, fx.Int32(1) - slot, m_c, ar_c, e_c, g_c

        def _g2_drain(t, slot, m_c, ar_c, e_c, g_c, col, steal):
            # Units until no ticket is left; G2_STEAL: then the next ``steal``
            # columns' remaining m-blocks, one column after the other.
            while t < total_m_blocks:
                t, slot, m_c, ar_c, e_c, g_c = _g2_new_step(t, slot, m_c, ar_c, e_c, g_c, col)
            if const_expr(steal > 0):
                k = fx.Int32(0)
                while k < fx.Int32(steal):
                    k = k + fx.Int32(1)
                    c1 = col + fx.Int32(1)
                    col = (c1 == fx.Int32(NB_CLAIM)).select(fx.Int32(0), c1)
                    t = _tk(claim(claim_ptr + fx.Int64(col) * fx.Int64(4)))
                    m_c, ar_c, e_c, g_c = _g2_first(t)
                    slot = fx.Int32(1)
                    while t < total_m_blocks:
                        t, slot, m_c, ar_c, e_c, g_c = _g2_new_step(t, slot, m_c, ar_c, e_c, g_c, col)

        def _g2_sgpr(v):
            # G2_TAIL bounds: wave-uniform values kept in SGPRs (readfirstlane).
            return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v).ir_value()))

        def _g2_tail_loop(t, slot, tl_t0, tl_end, step, resolve):
            # G2_TAIL half tickets [tl_t0, tl_end) (step: ticket stride of one
            # unit): own column first (t >= tl_t0 already), then neighbour ki:
            # +1, -1, +2, ... Every column has the same m-blocks, so tl_t0 /
            # tl_end hold for all. A neighbour is only claimed from once its
            # word is in its tail (words only grow), so a CTA never takes
            # another column's full unit; one claimed past tl_end is dropped
            # like any other. resolve(full-unit ticket) -> (m_block, A row,
            # m-block index of the unit_bx).
            tl_ki = fx.Int32(0)
            tl_col = dyn_n_block
            tl_ptr = ticket_ptr
            while tl_ki < fx.Int32(G2_TAIL_S + 1):
                if tl_ki > fx.Int32(0):
                    tl_mag = (tl_ki + fx.Int32(1)) // fx.Int32(2)
                    tl_off = ((tl_ki % fx.Int32(2)) == fx.Int32(1)).select(
                        tl_mag, fx.Int32(NB_CLAIM) - tl_mag)
                    tl_c = dyn_n_block + tl_off
                    tl_col = (tl_c >= fx.Int32(NB_CLAIM)).select(tl_c - fx.Int32(NB_CLAIM), tl_c)
                    tl_ptr = claim_ptr + fx.Int64(tl_col) * fx.Int64(4)
                    # Thread 0 claims only if the column is in its tail (else
                    # parks the end word); one LDS broadcast keeps the branch
                    # CTA-uniform (claim() pattern).
                    if tx_i32 == fx.Int32(0):
                        tl_w = fx.Int32(comm.load_i32_global_system_relaxed(tl_ptr))
                        tl_got = tl_end // fx.Int32(step)
                        if (_tk(tl_w) >= tl_t0) & (_tk(tl_w) < tl_end):
                            tl_got = fx.Int32(comm.atomic_add_agent(tl_ptr, fx.Int32(1)))
                        fx.ptr_store(tl_got, lds_typed_ptr(fx.Int32(lds_claim_off), T.i32, align=4))
                    fx.barrier()
                    t = _tk(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                        lds_typed_ptr(fx.Int32(lds_claim_off), T.i32, align=4)).ir_value())))
                    fx.barrier()
                    slot = fx.Int32(1)
                while t < tl_end:
                    tl_h = (t - tl_t0) // fx.Int32(step)
                    tl_mb, tl_ar, tl_ub = resolve(tl_t0 + fx.Int32(step) * (tl_h // fx.Int32(2)))
                    run_unit(tl_ub * num_n_blocks + tl_col * fx.Int32(NPAIR) + tl_h % fx.Int32(2),
                             tl_mb, tl_ar, ticket=t, slot=slot, tptr=tl_ptr, n_split=True)
                    fx.barrier()  # epilog LDS reads vs next A-load; also publishes the slot
                    t = _tk(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                        lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32,
                                      align=4)).ir_value())))
                    slot = fx.Int32(1) - slot
                tl_ki = tl_ki + fx.Int32(1)

        if const_expr(not remote_first and G2_NEW):
            t = claim()
            m_c, ar_c, e_c, g_c = _g2_first(t)
            _g2_drain(t, fx.Int32(1), m_c, ar_c, e_c, g_c, dyn_n_block, G2_STEAL)

        if const_expr(not remote_first and not G2_NEW):
            # The next ticket is fetched while this unit runs: thread 0 issues
            # the atomic before the A loads and parks the result in the other
            # LDS slot after them, so its latency hides behind the loads and
            # each unit keeps the single barrier the static loop had.
            pl_cut = total_m_blocks
            if const_expr(G2_TAIL):
                pl_a = total_m_blocks - fx.Int32(G2_TAIL_R)
                pl_t0 = _g2_sgpr((pl_a > fx.Int32(0)).select(pl_a, fx.Int32(0)))
                pl_end = _g2_sgpr(total_m_blocks + (total_m_blocks - pl_t0))
                pl_cut = pl_t0
            m_block = claim()
            slot = fx.Int32(1)
            while m_block < pl_cut:
                m_row0 = m_block * fx.Int32(GBM)
                if const_expr(PAD_SKIP_MAP):
                    # Group head entry: physical tile | real 32-row tiles << PSK_SHIFT.
                    a_ent = fx.Int32(rocdl.readfirstlane(
                        T.i32, fx.Int32(a_map_buf[m_row0 // fx.Int32(BM)]).ir_value()))
                    a_row = (a_ent & fx.Int32((1 << PSK_SHIFT) - 1)) * fx.Int32(BM)
                    a_nv = a_ent.shrui(fx.Int32(PSK_SHIFT))
                else:
                    a_row = a_map_buf[m_row0 // fx.Int32(BM)] * fx.Int32(BM)
                if const_expr(PAD_SKIP_MAP):
                    if a_nv == fx.Int32(0):
                        # Padding only (a zero-row expert's static group): no
                        # GEMM, no rows to push, no group wait. Take the next
                        # ticket as the unit's K loop would have.
                        if tx_i32 == fx.Int32(0):
                            fx.ptr_store(
                                fx.Int32(comm.atomic_add_agent(ticket_ptr, fx.Int32(1))),
                                lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32, align=4),
                            )
                    else:
                        if const_expr(PAD_SKIP_BM32):
                            if a_nv == fx.Int32(1):
                                run_unit((m_block * fx.Int32(GS)) * num_n_blocks + dyn_n0, m_block,
                                         a_row, slot=slot, bm=BM)
                            else:
                                run_unit(m_block * num_n_blocks + dyn_n0, m_block, a_row, slot=slot)
                        else:
                            run_unit(m_block * num_n_blocks + dyn_n0, m_block, a_row, slot=slot)
                elif const_expr(G2_EARLY):
                    run_unit(m_block * num_n_blocks + dyn_n0, m_block, a_row, slot=slot)
                else:
                    nxt = fx.Int32(0)
                    if tx_i32 == fx.Int32(0):
                        nxt = fx.Int32(comm.atomic_add_agent(ticket_ptr, fx.Int32(1)))
                    wait_group(a_row)
                    issue_all_a_loads(a_row)
                    if tx_i32 == fx.Int32(0):
                        fx.ptr_store(
                            nxt,
                            lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32, align=4),
                        )
                    rocdl.sched_barrier(0)
                    run_unit(m_block * num_n_blocks + dyn_n0, m_block, a_row)
                fx.barrier()  # epilog LDS reads vs next A-load; also publishes the slot
                m_block = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                    lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32,
                                  align=4)).ir_value()))
                slot = fx.Int32(1) - slot
            if const_expr(G2_TAIL):
                def _tl_pl(tf):
                    return tf, a_map_buf[(tf * fx.Int32(GBM)) // fx.Int32(BM)] * fx.Int32(BM), tf

                _g2_tail_loop(m_block, slot, pl_t0, pl_end, 1, _tl_pl)

        if const_expr(remote_first):
            # Tickets map remote-source m-blocks first, then local ones.
            # Stage1's sorted view is, per local expert e, its local tiles
            # then its remote tiles (each rounded up to the tile group), so
            # ticket -> m-block is a search over per-expert prefix sums.
            ec_base = arg_expert_count + _par * fx.Int64(expert_count_plane)
            ec_buf = ptr_buf_tensor(ec_base, fx.Int32)

            def _alloc(c):
                n = (c + fx.Int32(BM - 1)) // fx.Int32(BM)
                if const_expr(int(tile_group) > 1):
                    g = fx.Int32(int(tile_group))
                    n = ((n + g - fx.Int32(1)) // g) * g
                return n

            def _lds(off, i):
                return lds_typed_ptr(fx.Int32(off) + i * fx.Int32(4), T.i32, align=4)

            if tx_i32 < fx.Int32(LE):
                fx.ptr_store(_alloc(ec_buf[tx_i32]), _lds(tab_nl, tx_i32))
                fx.ptr_store(_alloc(ec_buf[tx_i32 + fx.Int32(LE)]), _lds(tab_nr, tx_i32))
            fx.barrier()
            if tx_i32 < fx.Int32(LE + 1):
                sl = fx.Int32(0)
                sr = fx.Int32(0)
                for _e in range_constexpr(LE):
                    before = fx.Int32(_e) < tx_i32
                    sl = sl + before.select(fx.Int32(fx.ptr_load(_lds(tab_nl, fx.Int32(_e)))), fx.Int32(0))
                    sr = sr + before.select(fx.Int32(fx.ptr_load(_lds(tab_nr, fx.Int32(_e)))), fx.Int32(0))
                fx.ptr_store(sl + sr, _lds(tab_base, tx_i32))
                fx.ptr_store(sr, _lds(tab_rp, tx_i32))
                fx.ptr_store(sl, _lds(tab_lp, tx_i32))
            fx.barrier()
            remote_total = fx.Int32(rocdl.readfirstlane(
                T.i32, fx.ptr_load(_lds(tab_rp, fx.Int32(LE))).ir_value()))

            def tmap(t, uniform=True):
                rem = t < remote_total
                tt = rem.select(t, t - remote_total)
                pre = rem.select(fx.Int32(tab_rp), fx.Int32(tab_lp))
                lo = fx.Int32(0)
                for _si in range_constexpr(len(SEARCH_STEPS)):
                    cand = lo + fx.Int32(SEARCH_STEPS[_si])
                    safe = (cand < fx.Int32(LE)).select(cand, fx.Int32(LE - 1))
                    v = fx.Int32(fx.ptr_load(lds_typed_ptr(pre + safe * fx.Int32(4), T.i32, align=4)))
                    lo = ((cand < fx.Int32(LE)) & (v <= tt)).select(cand, lo)
                pv = fx.Int32(fx.ptr_load(lds_typed_ptr(pre + lo * fx.Int32(4), T.i32, align=4)))
                m = (fx.Int32(fx.ptr_load(_lds(tab_base, lo)))
                     + rem.select(fx.Int32(fx.ptr_load(_lds(tab_nl, lo))), fx.Int32(0))
                     + (tt - pv))
                if const_expr(not uniform):
                    return m
                return fx.Int32(rocdl.readfirstlane(T.i32, m.ir_value()))

            if const_expr(G2_TMAP):
                # Ticket -> m-block for every ticket once (one thread a ticket):
                # a unit start then reads one LDS word instead of the search's
                # chain of dependent LDS reads.
                for _ti in range(tx_i32, _min_rt(total_m_blocks, fx.Int32(TMAP_N)), fx.Int32(THREADS_K1)):
                    fx.ptr_store(tmap(_ti, uniform=False), _lds(tab_map, _ti))
                fx.barrier()

            def _g2_tmap(t):
                if const_expr(G2_TMAP):
                    return fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(_lds(tab_map, t)).ir_value()))
                return tmap(t)

            if const_expr(sdma):
                # Chunk geometry of one half of L tickets: SD_CT tickets a chunk.
                # Recomputed where used, like _sd_tpc (no live VGPRs).
                def _sd_nchunks(L):
                    return (L + fx.Int32(SD_CT - 1)) // fx.Int32(SD_CT)

                def _sd_chunk_of(off, L):
                    # Chunk (within the half) of ticket offset off.
                    return off // fx.Int32(SD_CT)

                def _sd_chunk_start(ci, L):
                    # First ticket offset of chunk ci; the chunk count gives L.
                    return _min_rt(ci * fx.Int32(SD_CT), L)

                def _sd_lloc():
                    return _max_rt(total_m_blocks - remote_total, fx.Int32(0))

                def _sd_nrc():
                    return _sd_nchunks(remote_total)
                # Recomputed where used: kept live across the GEMM loop they spilled a VGPR.
                def _sd_tpc():
                    return _max_rt((total_m_blocks + fx.Int32(SD_PLAN_CTAS - 1))
                                   // fx.Int32(SD_PLAN_CTAS), fx.Int32(1))

                def _sd_gtb(tk, p):
                    # Rows for dest p in tickets before tk: the plan CTA's local
                    # prefix plus that CTA's offset; tk == total is the dest total.
                    at_end = tk == total_m_blocks
                    pcx = _min_rt(tk // _sd_tpc(), fx.Int32(SD_PLAN_CTAS - 1))
                    loc = fx.Int32(sd_tb_buf[at_end.select(fx.Int32(0), tk) * fx.Int32(8) + p])
                    off = fx.Int32(fx.ptr_load(lds_typed_ptr(
                        fx.Int32(lds_coff_off) + (pcx * fx.Int32(8) + p) * fx.Int32(4),
                        T.i32, align=4)))
                    tot = fx.Int32(fx.ptr_load(lds_typed_ptr(
                        fx.Int32(lds_splan_off + 64) + p * fx.Int32(4), T.i32, align=4)))
                    return at_end.select(tot, loc + off)

                def _sd_cdone_woff(c):
                    # Window offset of chunk c's counter (this parity).
                    return (sd_arrival_off + fx.Int64(SD_CDONE_B)
                            + fx.Int64(c) * fx.Int64(SD_CDONE_STRIDE * 4))

                def _sd_cdone(c):
                    return sd_arrival_ptr + fx.Int64(SD_CDONE_B) + fx.Int64(c) * fx.Int64(SD_CDONE_STRIDE * 4)

                def _sd_nch():
                    return _sd_nrc() + _sd_nchunks(_sd_lloc())

                def _sd_lds_i32(off, i):
                    return fx.Int32(fx.ptr_load(lds_typed_ptr(
                        fx.Int32(off) + i * fx.Int32(4), T.i32, align=4)))

                def _sd_lds_put(off, i, v):
                    fx.ptr_store(fx.Int32(v), lds_typed_ptr(
                        fx.Int32(off) + i * fx.Int32(4), T.i32, align=4))

                def _sd_peer(p):
                    return fx.Int64(fx.ptr_load(lds_typed_ptr(
                        fx.Int32(lds_peer_off) + p * fx.Int32(8), T.i64, align=8)))

                def _sdma_plan(pc_arg=None):
                    """One CTA lays out the send buffer before any GEMM2 row is
                    stored: per (ticket, dest) the exclusive prefix of rows
                    (tile_base, plus the end entry), per dest its run in the
                    send buffer (seg_off) and its landing base on the peer
                    (rbase, one remote atomic per dest).  Thread tx owns
                    tickets [tx*k, tx*k+k); counts go to tile_base and a
                    two-level LDS scan turns them into prefixes in place."""
                    n_tk = total_m_blocks
                    pc = bx_i32 - fx.Int32(SD_PLAN_BX) if pc_arg is None else pc_arg
                    c_base = pc * _sd_tpc()
                    n_loc = _min_rt(_max_rt(n_tk - c_base, fx.Int32(0)), _sd_tpc())
                    kper = (n_loc + fx.Int32(THREADS_K1 - 1)) // fx.Int32(THREADS_K1)
                    t_lo = c_base + tx_i32 * kper
                    t_hi = _min_rt(t_lo + kper, c_base + n_loc)
                    stids4 = ptr_buf_tensor(arg_stids, fx.Int32, unit_elems=4)
                    for _q in range_constexpr(8):
                        _sd_lds_put(SP_TOT, tx_i32 * fx.Int32(8) + fx.Int32(_q), fx.Int32(0))
                    for tk in range(t_lo, t_hi, fx.Int32(1)):
                        r0 = a_map_buf[tmap(tk, uniform=False)] * fx.Int32(32)
                        dsts = []
                        for _j in range_constexpr(BM // 4):
                            v4 = fx.Vector(buf_copy_load(
                                stids4, r0 // fx.Int32(4) + fx.Int32(_j), fx.Int32, unit_elems=4))
                            for _e in range_constexpr(4):
                                pk = fx.Int32(v4[_e])
                                t24 = pk & fx.Int32(0x00FFFFFF)
                                sk = pk.shrui(fx.Int32(24)) & fx.Int32(0xFF)
                                own = t24 >> fx.Int32(log2_max_tok)
                                ok = ((t24 < fx.Int32(recv_cap)) & (sk < fx.Int32(topk))
                                      & (own < fx.Int32(npes)))
                                dsts.append(ok.select(own & fx.Int32(7), fx.Int32(8)))
                        for _q in range_constexpr(8):
                            cq = fx.Int32(0)
                            for _d in dsts:
                                cq = cq + (_d == fx.Int32(_q)).select(fx.Int32(1), fx.Int32(0))
                            buf_copy_store(sd_tb_buf, tk * fx.Int32(8) + fx.Int32(_q), cq, fx.Int32)
                            ti = tx_i32 * fx.Int32(8) + fx.Int32(_q)
                            _sd_lds_put(SP_TOT, ti, _sd_lds_i32(SP_TOT, ti) + cq)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    # Level 1: 32 groups of 8 threads, per dest.
                    gq = tx_i32 & fx.Int32(7)
                    gg = tx_i32 >> fx.Int32(3)
                    gsum = fx.Int32(0)
                    for _i in range_constexpr(8):
                        gsum = gsum + _sd_lds_i32(
                            SP_TOT, (gg * fx.Int32(8) + fx.Int32(_i)) * fx.Int32(8) + gq)
                    _sd_lds_put(SP_GS, gg * fx.Int32(8) + gq, gsum)
                    fx.barrier()
                    if tx_i32 < fx.Int32(8):
                        run = fx.Int32(0)
                        for _g in range_constexpr(THREADS_K1 // 8):
                            gv = _sd_lds_i32(SP_GS, fx.Int32(_g * 8) + tx_i32)
                            _sd_lds_put(SP_GS, fx.Int32(_g * 8) + tx_i32, run)
                            run = run + gv
                        _sd_lds_put(SP_SUM, tx_i32, run)
                    fx.barrier()
                    # Level 2: this thread's exclusive prefix per dest.
                    gfirst = tx_i32 - gq
                    exq = []
                    for _q in range_constexpr(8):
                        e = _sd_lds_i32(SP_GS, gg * fx.Int32(8) + fx.Int32(_q))
                        for _i in range_constexpr(7):
                            e = e + (fx.Int32(_i) < gq).select(_sd_lds_i32(
                                SP_TOT, (gfirst + fx.Int32(_i)) * fx.Int32(8) + fx.Int32(_q)),
                                fx.Int32(0))
                        exq.append(e)
                    fx.barrier()
                    for _q in range_constexpr(8):
                        _sd_lds_put(SP_TOT, tx_i32 * fx.Int32(8) + fx.Int32(_q), exq[_q])
                    for tk in range(t_lo, t_hi, fx.Int32(1)):
                        for _q in range_constexpr(8):
                            ti = tx_i32 * fx.Int32(8) + fx.Int32(_q)
                            cq = fx.Int32(sd_tb_buf[tk * fx.Int32(8) + fx.Int32(_q)])
                            e = _sd_lds_i32(SP_TOT, ti)
                            buf_copy_store(sd_tb_buf, tk * fx.Int32(8) + fx.Int32(_q), e,
                                           fx.Int32, cache_modifier=19)
                            _sd_lds_put(SP_TOT, ti, e + cq)
                    plan_buf = ptr_buf_tensor(arg_sd_plan, fx.Int32)
                    if tx_i32 < fx.Int32(8):
                        buf_copy_store(plan_buf, fx.Int32(SD_W_CTOT) + pc * fx.Int32(8) + tx_i32,
                                       _sd_lds_i32(SP_SUM, tx_i32), fx.Int32, cache_modifier=19)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    # The last plan CTA to arrive turns the per-CTA counts into
                    # offsets and finishes the plan.
                    if tx_i32 == fx.Int32(0):
                        prev = fx.Int32(comm.atomic_add_agent_acq_rel(
                            fx.Int64(arg_sd_plan) + fx.Int64(SD_W_CNT * 4), fx.Int32(1)))
                        _sd_lds_put(SP_GS, fx.Int32(0), prev)
                    fx.barrier()
                    last = fx.Int32(rocdl.readfirstlane(T.i32, _sd_lds_i32(
                        SP_GS, fx.Int32(0)).ir_value())) == fx.Int32(SD_PLAN_CTAS - 1)
                    if tx_i32 == fx.Int32(0):
                        _sd_lds_put(SP_GS, fx.Int32(SP_LAST), last.select(fx.Int32(1), fx.Int32(0)))
                    if last:
                        # This parity's counters were last read by the copy
                        # engine two generations ago (done before any peer
                        # finished that kernel2).
                        for c in range(tx_i32, _sd_nch(), fx.Int32(THREADS_K1)):
                            comm.store_i32_global_system_relaxed(_sd_cdone(c), fx.Int32(0))
                    if last & (tx_i32 < fx.Int32(8)):
                        run = fx.Int32(0)
                        for _c in range_constexpr(SD_PLAN_CTAS):
                            cv = fx.Int32(comm.load_i32_global_system_relaxed(
                                fx.Int64(arg_sd_plan)
                                + fx.Int64((SD_W_CTOT + _c * 8) * 4) + fx.Int64(tx_i32) * fx.Int64(4)))
                            buf_copy_store(plan_buf, fx.Int32(SD_W_COFF + _c * 8) + tx_i32, run,
                                           fx.Int32, cache_modifier=19)
                            run = run + cv
                        _sd_lds_put(SP_SUM, tx_i32, run)
                    fx.barrier()
                    if last & (tx_i32 < fx.Int32(8)):
                        n_p = _sd_lds_i32(SP_SUM, tx_i32)
                        seg = fx.Int32(0)
                        for _q in range_constexpr(8):
                            n_q = _sd_lds_i32(SP_SUM, fx.Int32(_q))
                            seg = seg + ((fx.Int32(_q) < tx_i32)
                                         & (fx.Int32(_q) != fx.Int32(i32_local_rank))).select(
                                n_q, fx.Int32(0))
                        sd_n = (tx_i32 != fx.Int32(i32_local_rank)).select(n_p, fx.Int32(0))
                        # Landing rows on dest tx: claimed once per (us, dest);
                        # the dest zeroes its counter at the end of its kernel2.
                        rb = fx.Int32(comm.atomic_add_system(
                            _sd_peer(tx_i32) + arrival_delta_rt + fx.Int64(SD_CTR_B), n_p))
                        plan_buf = ptr_buf_tensor(arg_sd_plan, fx.Int32)
                        buf_copy_store(plan_buf, tx_i32, seg, fx.Int32, cache_modifier=19)
                        buf_copy_store(plan_buf, tx_i32 + fx.Int32(8), rb, fx.Int32,
                                       cache_modifier=19)
                        buf_copy_store(plan_buf, tx_i32 + fx.Int32(16), n_p, fx.Int32,
                                       cache_modifier=19)
                        buf_copy_store(plan_buf, tx_i32 + fx.Int32(24), sd_n, fx.Int32,
                                       cache_modifier=19)
                    if last & (tx_i32 == fx.Int32(0)):
                        # Nobody else touches the count again this forward.
                        buf_copy_store(plan_buf, fx.Int32(SD_W_CNT), fx.Int32(0), fx.Int32,
                                       cache_modifier=19)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    fx.barrier()
                    if last & (tx_i32 == fx.Int32(0)):
                        comm.fence_system_release()
                        comm.store_i64_global_system_relaxed(
                            fx.Int64(arg_sd_plan) + fx.Int64(128), i64_generation)

                def _sdma_signal(sd, p):
                    # 4 bytes into the peer's spare word, only to carry the
                    # trailing signal: the queue is FIFO, so it lands after
                    # every put before it.
                    sd.put_ptr(p, _sd_peer(p) + arrival_delta_rt + fx.Int64(SD_SIG_B),
                               fx.Int64(arg_sd_plan), fx.Int64(4), fx.Int32(0),
                               remote_signal=True, aggregate=True)

                def _sdma_post():
                    """Post the whole forward's SDMA work at once, one lane per
                    peer: per chunk an engine-side wait (counter >= its units),
                    and a put each time ~SD_PUT_B bytes for that peer have
                    built up (or at the remote-half end / the last chunk); a
                    signal after the remote half and one at the end; then one
                    doorbell.  No CU polls anything: the copy engine starts a
                    put the moment its chunks are counted."""
                    p = tx_i32
                    if (p < fx.Int32(gpus_per_node)) & (p != fx.Int32(i32_local_rank)):
                        sd = cco.DevComm(
                            region_local_dev_comm(arena_ptr, len(buffer_regions))
                            if buffer_regions else dev_comm).sdma()
                        nrc = _sd_nrc()
                        nch = _sd_nch()
                        seg = _sd_lds_i32(lds_splan_off, p)
                        rb = _sd_lds_i32(lds_splan_off + 32, p)
                        cap = _sd_lds_i32(lds_splan_off + 96, p)
                        _sd_lds_put(SP_GS, fx.Int32(SP_RUN) + p, fx.Int32(0))
                        if nrc == fx.Int32(0):
                            _sdma_signal(sd, p)
                        for c in range(fx.Int32(0), nch, fx.Int32(1)):
                            rem = c < nrc
                            hl = rem.select(remote_total, _sd_lloc())
                            hb = rem.select(fx.Int32(0), remote_total)
                            ci = rem.select(c, c - nrc)
                            c_t0 = hb + _sd_chunk_start(ci, hl)
                            c_t1 = hb + _sd_chunk_start(ci + fx.Int32(1), hl)
                            need = (c_t1 - c_t0) * fx.Int32(num_n_blocks_c)
                            sd.post_wait_mem(p, fx.Int32(0), sd_arrival_win, _sd_cdone_woff(c), need,
                                             cmp=cco.SdmaCmp.GE, aggregate=True)
                            hi = _min_rt(_sd_gtb(c_t1, p), cap)
                            run = _sd_lds_i32(SP_GS, fx.Int32(SP_RUN) + p)
                            # The last chunk of each half gets its own put.
                            edge = (c == nrc - fx.Int32(1)) | (c == nch - fx.Int32(1))
                            if edge | ((hi - run) * fx.Int32(SD_RB) >= fx.Int32(SD_PUT_B)):
                                s_lo = seg + run
                                s_hi = _min_rt(seg + hi, fx.Int32(SD_ROWS))
                                if s_hi > s_lo:
                                    sd.put_ptr(
                                        p, _sd_peer(p) + fx.Int64(rb + run) * fx.Int64(SD_RB),
                                        fx.Int64(arg_sd_send) + fx.Int64(s_lo) * fx.Int64(SD_RB),
                                        fx.Int64(s_hi - s_lo) * fx.Int64(SD_RB), fx.Int32(0),
                                        aggregate=True)
                                if const_expr(TRK):  # noqa: SIM102
                                    if s_hi > s_lo:
                                        # This peer queue is FIFO: the prefix lands only
                                        # after the preceding row put. Each source word
                                        # is unique until all SDMA signals finish.
                                        src_prog = (fx.Int64(arg_tr_sdprog)
                                            + fx.Int64(p * fx.Int32(SD_MAXCH) + c) * fx.Int64(8))
                                        comm.store_i64_global_system_relaxed(src_prog,
                                            ((i64_generation & fx.Int64(0xFFFFFFFF)) << fx.Int64(32))
                                            | fx.Int64(rb + s_hi - seg))
                                        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                                        sd.put_ptr(p, _sd_peer(p) + arrival_delta_rt
                                            + fx.Int64(TRL["prog"]) + fx.Int64(i32_local_rank) * fx.Int64(8),
                                            src_prog, fx.Int64(8), fx.Int32(0), aggregate=True)
                                _sd_lds_put(SP_GS, fx.Int32(SP_RUN) + p, hi)
                                if c == nrc - fx.Int32(1):
                                    _sdma_signal(sd, p)
                        _sdma_signal(sd, p)
                        sd.commit(p, fx.Int32(0))

                if const_expr(plan_ctx is not None):
                    # Single kernel: the CTAs that skipped GMM1 arrive here
                    # hundreds of us early and take the plan parts round
                    # robin; compute CTAs find the plan done.
                    plan_e, plan_n = plan_ctx
                    is_plan = plan_e >= fx.Int32(0)
                    if tx_i32 == fx.Int32(0):
                        _sd_lds_put(SP_GS, fx.Int32(SP_LAST), fx.Int32(0))
                    fx.barrier()
                    if is_plan:
                        for plan_pc in range(plan_e, fx.Int32(SD_PLAN_CTAS), plan_n):
                            _sdma_plan(plan_pc)
                else:
                    is_plan = bx_i32 >= fx.Int32(SD_PLAN_BX)
                    if is_plan:
                        _sdma_plan()
                ktrace.range_push("wait:s2 sdma plan")
                if tx_i32 == fx.Int32(0):
                    comm.spin_until_ge_i64_sleep_relaxed(
                        fx.Int64(arg_sd_plan) + fx.Int64(128), i64_generation, 1)
                fx.barrier()
                ktrace.range_pop()
                if tx_i32 < fx.Int32(32):
                    _sd_lds_put(lds_splan_off, tx_i32, comm.load_i32_global_system_relaxed(
                        fx.Int64(arg_sd_plan) + fx.Int64(tx_i32) * fx.Int64(4)))
                if tx_i32 < fx.Int32(SD_PLAN_CTAS * 8):
                    _sd_lds_put(lds_coff_off, tx_i32, comm.load_i32_global_system_relaxed(
                        fx.Int64(arg_sd_plan) + fx.Int64(SD_W_COFF * 4)
                        + fx.Int64(tx_i32) * fx.Int64(4)))
                fx.barrier()
                if is_plan & (fx.Int32(rocdl.readfirstlane(T.i32, _sd_lds_i32(
                        SP_GS, fx.Int32(SP_LAST)).ir_value())) == fx.Int32(1)):
                    ktrace.range_push("S2 sdma post")
                    _sdma_post()
                    fx.barrier()  # the poster's LDS run slots vs the first A load
                    ktrace.range_pop()

                def _sd_count(tk, local_half):
                    # After the unit's barrier: every wave drained its stores.
                    if tx_i32 == fx.Int32(0):
                        if const_expr(local_half):
                            c = _sd_nrc() + _sd_chunk_of(tk - remote_total, _sd_lloc())
                        else:
                            c = _sd_chunk_of(tk, remote_total)
                        # System scope: the copy engine reads the counter
                        # from memory, not from an XCD's L2.
                        # One unit = GS tiles x NPAIR n_blocks of the chunk's count.
                        comm.atomic_add_system(_sd_cdone(c), fx.Int32(GS * NPAIR))

            def _tr_lw(i):
                # LDS words 4..7 of the claim area, for the rail hooks.
                return lds_typed_ptr(fx.Int32(lds_claim_off + 16 + 4 * i), T.i32, align=4)

            # The last of an m-block's NB_CLAIM column units (each CTA walks
            # one column group) finds the rows complete: every unit's pushes
            # drained at its barrier and released through the agent counter.
            # It adds one per row to the row's destination counter; whoever
            # brings it to 0 enqueues the token there (see tr_layout).  Split
            # in a thread-0 part and a whole-CTA part so the rail hook's
            # barrier serves both.
            def _tr_count_tx0(mb):
                _mc = fx.Int64(arg_tr_mcnt) + fx.Int64(mb) * fx.Int64(4)
                _c = fx.Int32(comm.atomic_add_agent_acq_rel(_mc, fx.Int32(1)))
                _l = (_c + fx.Int32(1)) == fx.Int32(NB_CLAIM)
                if _l:
                    comm.atomic_add_agent(_mc, fx.Int32(-NB_CLAIM))
                fx.ptr_store(_l.select(fx.Int32(1), fx.Int32(0)), lds_typed_ptr(
                    fx.Int32(lds_claim_off + 12), T.i32, align=4))

            def _tr_count_rows():
                _last = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lds_typed_ptr(
                    fx.Int32(lds_claim_off + 12), T.i32, align=4)).ir_value()))
                if _last != fx.Int32(0):  # noqa: SIM102
                    if tx_i32 < fx.Int32(GBM):
                        pk = fx.Int32(fx.ptr_load(lds_typed_ptr(
                            fx.Int32(lds_packed_off) + tx_i32 * fx.Int32(4), T.i32, align=4)))
                        t24 = pk & fx.Int32(0x00FFFFFF)
                        sk = pk.shrui(fx.Int32(24)) & fx.Int32(0xFF)
                        own = t24 >> fx.Int32(log2_max_tok)
                        ok = ((t24 < fx.Int32(recv_cap)) & (sk < fx.Int32(topk))
                              & (own < fx.Int32(npes)))
                        if ok:
                            dpe = own & fx.Int32(gpus_per_node - 1)
                            tok = t24 & fx.Int32(mask_max_tok)
                            trb = fx.Int64(fx.ptr_load(lds_typed_ptr(
                                fx.Int32(lds_peer_off) + dpe * fx.Int32(8), T.i64,
                                align=8))) + arrival_delta_rt
                            old = fx.Int32(comm.atomic_add_system(
                                trb + fx.Int64(TRL["cnt"]) + fx.Int64(tok) * fx.Int64(4),
                                fx.Int32(1)))
                            if old == fx.Int32(-1):
                                # One unique last arrival publishes this token.
                                # Its counter protects inv and direct-store rows;
                                # the receiver separately checks SDMA landing.
                                comm.store_i64_global_system_relaxed(
                                    trb + fx.Int64(TRL["q"]) + fx.Int64(tok) * fx.Int64(8),
                                    i64_generation)

            if const_expr(TRK):
                for w in range(tx_i32, fx.Int32(TR_OWNER_WORDS * WAVES + 2),
                               fx.Int32(THREADS_K1)):
                    fx.ptr_store(fx.Int32(0), _tr_lw(12 + w))
                fx.barrier()
            if const_expr(G2_NEW):
                # Same phases as below; G2_STEAL only in the last (local)
                # phase, after boundary_hook: by then every column's remote
                # tickets are claimed and done, so a stolen ticket is local.
                t = _gs(claim())
                m_c, ar_c, e_c, g_c = _g2_first(t)
                slot = fx.Int32(1)
                col = dyn_n_block
                while t < remote_total:
                    t, slot, m_c, ar_c, e_c, g_c = _g2_new_step(t, slot, m_c, ar_c, e_c, g_c, col)
                if const_expr(not EPI_DRAIN):
                    # Every wave's remote-half scatter retired before the count.
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                if tx_i32 == fx.Int32(0):
                    rdone = fx.Int32(comm.atomic_add_agent(
                        arg_arrival_count + fx.Int64((claim_word + num_n_blocks_c + 1) * 4),
                        fx.Int32(1)))
                    if rdone == fx.Int32(n_workers - 1):
                        comm.fence_system_release()
                        for _p in range_constexpr(gpus_per_node):
                            peer = fx.Int64(fx.ptr_load(lds_typed_ptr(
                                fx.Int32(lds_peer_off + _p * 8), T.i64, align=8)))
                            comm.store_i64_global_system_relaxed(
                                peer + arrival_delta_rt
                                + fx.Int64(i32_local_rank + fx.Int32(gpus_per_node)) * fx.Int64(8),
                                i64_generation)
                if const_expr(boundary_hook is not None):
                    rdy = (t < total_m_blocks).select(fx.Int32(0), fx.Int32(1))
                    while rdy == fx.Int32(0):
                        t, slot, m_c, ar_c, e_c, g_c = _g2_new_step(t, slot, m_c, ar_c, e_c, g_c, col)
                        boundary_probe(lds_typed_ptr(fx.Int32(lds_claim_off + 8), T.i32, align=4))
                        fx.barrier()
                        r = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lds_typed_ptr(
                            fx.Int32(lds_claim_off + 8), T.i32, align=4)).ir_value()))
                        rdy = (t < total_m_blocks).select(r, fx.Int32(1))
                    boundary_hook(lds_typed_ptr(fx.Int32(lds_claim_off + 8), T.i32, align=4))
                _g2_drain(t, slot, m_c, ar_c, e_c, g_c, col,
                          G2_STEAL if boundary_hook is not None else 0)
            if const_expr(G2_1LOOP):
                # One loop, phase ph: 0 remote units, 1 local units probing for
                # the remote half (boundary hook pending), 2 local units. All
                # values uniform (t is readfirstlane'd), so the branches and
                # their barriers are CTA-uniform.
                has_hook = boundary_hook is not None
                t = _gs(claim())
                slot = fx.Int32(1)
                ph = fx.Int32(0)
                r = fx.Int32(0)
                live = fx.Int32(1)
                while live != fx.Int32(0):
                    if (ph == fx.Int32(0)) & (t >= remote_total):
                        if const_expr(not EPI_DRAIN):
                            # Every wave's remote-half scatter retired before the count.
                            fx.rocdl.s_waitcnt(vmcnt=0)
                            fx.barrier()
                        if tx_i32 == fx.Int32(0):
                            g1l_rd = fx.Int32(comm.atomic_add_agent(
                                arg_arrival_count + fx.Int64((claim_word + num_n_blocks_c + 1) * 4),
                                fx.Int32(1)))
                            if g1l_rd == fx.Int32(n_workers - 1):
                                comm.fence_system_release()
                                for _p in range_constexpr(gpus_per_node):
                                    g1l_peer = fx.Int64(fx.ptr_load(lds_typed_ptr(
                                        fx.Int32(lds_peer_off + _p * 8), T.i64, align=8)))
                                    comm.store_i64_global_system_relaxed(
                                        g1l_peer + arrival_delta_rt
                                        + fx.Int64(i32_local_rank + fx.Int32(gpus_per_node))
                                        * fx.Int64(8),
                                        i64_generation)
                        ph = fx.Int32(1 if has_hook else 2)
                    if const_expr(has_hook):
                        if (ph == fx.Int32(1)) & ((t >= total_m_blocks) | (r != fx.Int32(0))):
                            boundary_hook(lds_typed_ptr(fx.Int32(lds_claim_off + 8), T.i32, align=4))
                            ph = fx.Int32(2)
                    if t < total_m_blocks:
                        g1l_mb = tmap(t)
                        g1l_r0 = g1l_mb * fx.Int32(BM)
                        g1l_ar = a_map_buf[g1l_r0 // fx.Int32(32)] * fx.Int32(32) + g1l_r0 % fx.Int32(32)
                        g1l_bx = (g1l_mb // fx.Int32(GS) if GS > 1 else g1l_mb) * num_n_blocks + dyn_n0
                        run_unit(g1l_bx, g1l_mb, g1l_ar, ticket=t, slot=slot)
                        fx.barrier()  # epilog LDS reads vs next A-load; also publishes the slot
                        t = _gs(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                            lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32,
                                          align=4)).ir_value())))
                        slot = fx.Int32(1) - slot
                        if const_expr(has_hook):
                            if ph == fx.Int32(1):
                                boundary_probe(lds_typed_ptr(fx.Int32(lds_claim_off + 8), T.i32, align=4))
                                fx.barrier()
                                r = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lds_typed_ptr(
                                    fx.Int32(lds_claim_off + 8), T.i32, align=4)).ir_value()))
                    else:
                        # Past the last ticket the phases above have all run.
                        live = fx.Int32(0)
            if const_expr(not G2_NEW and not G2_1LOOP):
                # G2_TAIL: tickets [tl_t0, total) of a column are its last
                # local units; as half tickets they span [tl_t0, tl_end).
                tl_cut = total_m_blocks
                if const_expr(G2_TAIL):
                    # Uniform bounds in SGPRs: total_m_blocks comes from a
                    # vector load, and at t1024 (BM96, 256 VGPRs) two more VGPRs
                    # live across the local phase spilled the K loops.
                    tl_a = total_m_blocks - fx.Int32(GS * G2_TAIL_R)
                    tl_t0 = _g2_sgpr((tl_a > remote_total).select(tl_a, remote_total))
                    tl_end = _g2_sgpr(total_m_blocks + (total_m_blocks - tl_t0))
                    tl_cut = tl_t0
                t = _gs(claim())
                slot = fx.Int32(1)
                while t < remote_total:
                    m_block = tmap(t)
                    m_row0 = m_block * fx.Int32(BM)
                    a_row = a_map_buf[m_row0 // fx.Int32(32)] * fx.Int32(32) + m_row0 % fx.Int32(32)
                    unit_bx = (m_block // fx.Int32(GS) if GS > 1 else m_block) * num_n_blocks + dyn_n0
                    if const_expr(G2_EARLY):
                        run_unit(unit_bx, m_block, a_row, ticket=t, slot=slot)
                    else:
                        nxt = fx.Int32(0)
                        if tx_i32 == fx.Int32(0):
                            nxt = fx.Int32(comm.atomic_add_agent(ticket_ptr, fx.Int32(1)))
                        wait_group(a_row)
                        issue_all_a_loads(a_row)
                        if tx_i32 == fx.Int32(0):
                            fx.ptr_store(
                                nxt,
                                lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32, align=4),
                            )
                        rocdl.sched_barrier(0)
                        run_unit(unit_bx, m_block, a_row, ticket=t)
                    fx.barrier()  # epilog LDS reads vs next A-load; also publishes the slot
                    if const_expr(sdma):
                        _sd_count(t, False)
                    if const_expr(unit_hook is not None):  # token_ready only
                        # The hook emits IR synchronously in this iteration; it never stores the callback.
                        unit_hook(_tr_lw, lambda: _tr_count_tx0(m_block), _tr_count_rows)  # noqa: B023
                    t = _gs(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                        lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32,
                                      align=4)).ir_value())))
                    slot = fx.Int32(1) - slot
                # This CTA has no remote m-block left (its held ticket is local or
                # past the end).  The last CTA here tells the node peers that the
                # remote-source half of kernel1 has been pushed (word 8 + local
                # rank), so they can reduce and ship the remote plane while the
                # local half is still in GEMM2.
                if const_expr(not TRK):  # noqa: SIM102
                    if const_expr(not EPI_DRAIN):
                        # Every wave's remote-half scatter retired before the count.
                        fx.rocdl.s_waitcnt(vmcnt=0)
                        fx.barrier()
                    if tx_i32 == fx.Int32(0):
                        rdone = fx.Int32(comm.atomic_add_agent(
                            arg_arrival_count + fx.Int64((claim_word + num_n_blocks_c + 1) * 4),
                            fx.Int32(1)))
                        if rdone == fx.Int32(n_workers - 1):
                            comm.fence_system_release()
                            for _p in range_constexpr(gpus_per_node):
                                peer = fx.Int64(fx.ptr_load(lds_typed_ptr(
                                    fx.Int32(lds_peer_off + _p * 8), T.i64, align=8)))
                                comm.store_i64_global_system_relaxed(
                                    peer + arrival_delta_rt
                                    + fx.Int64(i32_local_rank + fx.Int32(gpus_per_node)) * fx.Int64(8),
                                    i64_generation)
                if const_expr(boundary_hook is not None):  # passed together with boundary_probe
                    # Part 1 (remote plane reduce + rail post) runs once every
                    # node peer's remote half is in.  Until then keep doing local
                    # units, probing (local words only) after each one; with the
                    # tickets gone it runs anyway and waits inside.
                    rdy = (t < tl_cut).select(fx.Int32(0), fx.Int32(1))
                    while rdy == fx.Int32(0):
                        m_block = tmap(t)
                        m_row0 = m_block * fx.Int32(BM)
                        a_row = a_map_buf[m_row0 // fx.Int32(32)] * fx.Int32(32) + m_row0 % fx.Int32(32)
                        unit_bx = (m_block // fx.Int32(GS) if GS > 1 else m_block) * num_n_blocks + dyn_n0
                        if const_expr(G2_EARLY):
                            run_unit(unit_bx, m_block, a_row, ticket=t, slot=slot)
                        else:
                            nxt = fx.Int32(0)
                            if tx_i32 == fx.Int32(0):
                                nxt = fx.Int32(comm.atomic_add_agent(ticket_ptr, fx.Int32(1)))
                            wait_group(a_row)
                            issue_all_a_loads(a_row)
                            if tx_i32 == fx.Int32(0):
                                fx.ptr_store(
                                    nxt,
                                    lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32, align=4),
                                )
                            rocdl.sched_barrier(0)
                            run_unit(unit_bx, m_block, a_row, ticket=t)
                        fx.barrier()  # epilog LDS reads vs next A-load; also publishes the slot
                        if const_expr(sdma):
                            _sd_count(t, True)
                        t = _gs(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                            lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32,
                                          align=4)).ir_value())))
                        slot = fx.Int32(1) - slot
                        boundary_probe(lds_typed_ptr(fx.Int32(lds_claim_off + 8), T.i32, align=4))
                        fx.barrier()
                        r = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lds_typed_ptr(
                            fx.Int32(lds_claim_off + 8), T.i32, align=4)).ir_value()))
                        rdy = (t < tl_cut).select(r, fx.Int32(1))
                    boundary_hook(lds_typed_ptr(fx.Int32(lds_claim_off + 8), T.i32, align=4))
                while t < tl_cut:
                    m_block = tmap(t)
                    m_row0 = m_block * fx.Int32(BM)
                    a_row = a_map_buf[m_row0 // fx.Int32(32)] * fx.Int32(32) + m_row0 % fx.Int32(32)
                    unit_bx = (m_block // fx.Int32(GS) if GS > 1 else m_block) * num_n_blocks + dyn_n0
                    if const_expr(G2_EARLY):
                        run_unit(unit_bx, m_block, a_row, ticket=t, slot=slot)
                    else:
                        nxt = fx.Int32(0)
                        if tx_i32 == fx.Int32(0):
                            nxt = fx.Int32(comm.atomic_add_agent(ticket_ptr, fx.Int32(1)))
                        wait_group(a_row)
                        issue_all_a_loads(a_row)
                        if tx_i32 == fx.Int32(0):
                            fx.ptr_store(
                                nxt,
                                lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32, align=4),
                            )
                        rocdl.sched_barrier(0)
                        run_unit(unit_bx, m_block, a_row, ticket=t)
                    fx.barrier()  # epilog LDS reads vs next A-load; also publishes the slot
                    if const_expr(sdma):
                        _sd_count(t, True)
                    if const_expr(unit_hook is not None):
                        unit_hook(_tr_lw, None, None)
                    t = _gs(fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(
                        lds_typed_ptr(fx.Int32(lds_claim_off) + slot * fx.Int32(4), T.i32,
                                      align=4)).ir_value())))
                    slot = fx.Int32(1) - slot
                if const_expr(G2_TAIL):
                    def _tl_rf(tf):
                        tl_mb = tmap(tf)
                        tl_r0 = tl_mb * fx.Int32(BM)
                        tl_ar = a_map_buf[tl_r0 // fx.Int32(32)] * fx.Int32(32) + tl_r0 % fx.Int32(32)
                        return tl_mb, tl_ar, (tl_mb // fx.Int32(GS) if GS > 1 else tl_mb)

                    _g2_tail_loop(t, slot, tl_t0, tl_end, GS, _tl_rf)

        # Arrival is published once per kernel, not per row: every token's
        # top-k rows are spread over all experts, so a consumer could not start
        # a chunk before essentially all of kernel1 anyway.  Each CTA drained
        # its payload stores after every unit; the last CTA to finish clears
        # the claim words, then tells each node peer (word = our local rank in
        # its arrival region, value = generation, so nothing needs clearing).
        def _count_and_publish(target):
            done_ptr = arg_arrival_count + fx.Int64((claim_word + num_n_blocks_c) * 4)
            done = fx.Int32(comm.atomic_add_agent(done_ptr, fx.Int32(1)))
            if done == target - fx.Int32(1):
                if const_expr(CLR_RLX):
                    comm.fence_system_release()
                    for _w in range_constexpr(num_n_blocks_c + (2 if remote_first else 1)):
                        comm.store_i32_global_system_relaxed(
                            arg_arrival_count + fx.Int64((claim_word + _w) * 4), fx.Int32(0))
                else:
                    for _w in range_constexpr(num_n_blocks_c + (2 if remote_first else 1)):
                        comm.store_i32_system(
                            arg_arrival_count + fx.Int64(claim_word * 4), fx.Int32(_w), fx.Int32(0))
                comm.fence_system_release()
                for _p in range_constexpr(gpus_per_node):
                    peer = fx.Int64(fx.ptr_load(lds_typed_ptr(
                        fx.Int32(lds_peer_off + _p * 8), T.i64, align=8)))
                    comm.store_i64_global_system_relaxed(
                        peer + arrival_delta_rt
                        + fx.Int64(i32_local_rank) * fx.Int64(8),
                        i64_generation)
        ktrace.range_push("S2 k1 publish")

        if const_expr(not EPI_DRAIN):
            fx.rocdl.s_waitcnt(vmcnt=0)  # this wave's scatter stores, once (EPI_DRAIN=0)
        fx.barrier()
        if tx_i32 == fx.Int32(0):
            _count_and_publish(fx.Int32(n_workers))
        ktrace.range_pop()

        # Source completion covers inv and direct-store payload, independent
        # of the receiver's remote-token reductions. SDMA consumers still
        # wait for the engine signal. Do not gate the local plane on a remote
        # reducer's tail; only drain that tail before returning to kernel2.
        if const_expr(tail_hook is not None):
            tail_hook(_tr_lw)

    return SimpleNamespace(
        kernel_name=kernel_name, body=k1_body, grid_ctas=grid_ctas,
        remote_first=remote_first, token_ready=TRK, sd_plan_bx=SD_PLAN_BX,
        threads=THREADS_K1, lds_bytes=int(lds_bytes))


def peer_table_launcher(gpus_per_node: int, npes: int, *, lsa_peer_base: int = 0):
    """One-off kernel filling ``arg_p2p``: each peer's plane_slot_inbox base.

    CCO's ``lsa_ptr`` is device-only (the host cannot see a peer's VA), so the
    table is written by a tiny kernel.  The push target is the GPU with the
    owner's local index (``owner_rank & (gpus_per_node - 1)``), so only the
    first ``gpus_per_node`` entries are addressed; the rest hold peer 0's base
    so an index the valid bit already rejects is never a wild pointer.
    """
    local_peers = int(gpus_per_node)
    total = int(npes)
    peer_base = int(lsa_peer_base)
    if peer_base < 0 or peer_base % local_peers:
        raise ValueError("LSA peer base must align to a logical GPU node")

    @flyc.kernel(known_block_size=[64, 1, 1])
    def fill_peer_table(window: fx.Int64, table: fx.Int64, offset: fx.Int64):
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            for peer in range(local_peers):
                address = fx.Int64(cco.Window(window).lsa_ptr(fx.Int32(peer_base + peer), offset))
                comm.store_i64_global_relaxed(
                    table + fx.Int64(peer * 8), address)
            fallback = fx.Int64(cco.Window(window).lsa_ptr(fx.Int32(peer_base), offset))
            for peer in range(local_peers, total):
                comm.store_i64_global_relaxed(
                    table + fx.Int64(peer * 8), fallback)

    @flyc.jit
    def launch(window: fx.Int64, table: fx.Int64, offset: fx.Int64,
               stream: fx.Stream):
        fill_peer_table(window, table, offset).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


THREADS = 512  # kernel2 CTA width: 8 waves, the shape of the fused stage2 and single kernel


def stage2_scratch_layout(source_nodes, max_tokens, chunk_tokens, num_qp=8):
    """Allocate disjoint i32 scratch spans from topology and chunk geometry."""
    nodes, tokens, chunk_size, qps = map(
        int, (source_nodes, max_tokens, chunk_tokens, num_qp))
    if nodes < 2 or min(tokens, chunk_size, qps) <= 0:
        raise ValueError("Stage2 scratch needs at least two nodes and positive geometry")
    chunks = _ceil_div(tokens, chunk_size)
    peer_qps = (nodes - 1) * qps
    # One WQE counter and one i64 RAIL request per (peer, QP), followed
    # by independent scalar state. Requests must never alias SDMA's epoch.
    req = _ceil_div(peer_qps, 16) * 16
    sdma_epoch = req + 2 * peer_qps
    final = sdma_epoch + 1
    chunk = _ceil_div(final + 1, 64) * 64
    p3 = chunk + nodes * chunks
    return {"wqe": 0, "req": req, "sdma_epoch": sdma_epoch,
            "final": final, "chunk": chunk, "p3": p3,
            "words": _ceil_div(p3 + chunks, 64) * 64}


def _ceil_div(a, b):
    return (a + b - 1) // b


def _ceil_div_rt(a, b):
    """Compute runtime ceiling division, supporting tail chunks without divisibility."""
    return (a + b - fx.Int32(1)) // b


def _min_rt(a, b):
    return (a < b).select(a, b)


def _max_rt(a, b):
    return (a > b).select(a, b)


@flyc.jit
def _fp8_scale_for_leader(is_leader, local_max):
    e8m0 = fx.Int32(0)
    if is_leader:
        max_bits = local_max.bitcast(fx.Int32)
        working_bits = (local_max * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(
            fx.Int32
        )
        mantissa = working_bits & fx.Int32(0x7FFFFF)
        biased_exp = (working_bits >> fx.Int32(23)) & fx.Int32(0xFF)
        e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
        e8m0 = (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)
        e8m0 = (max_bits == fx.Int32(0)).select(fx.Int32(0), e8m0)
    return e8m0


def _fp8_encode8(vals, lane, *, VEC):
    """Convert VEC f32 values to packed i32 words, E8M0 scale, and block-leader flag.

    Match kernel1's p2p_scatter_epilog push path. For VEC=8, each 32-element scale
    block spans four lanes, so reduce maxima across lane^1 and lane^2.
    """
    group_lanes = 32 // VEC
    local_max = fabs_f32(vals[0])
    for q in range_constexpr(1, VEC):
        local_max = local_max.maximumf(fabs_f32(vals[q]))
    max_bits = local_max.bitcast(fx.Int32)
    for xor_lane in (1, 2):
        if xor_lane < group_lanes:
            remote_bits = rocdl.ds_bpermute(
                T.i32, (lane ^ fx.Int32(xor_lane)) * fx.Int32(4), max_bits)
            local_max = local_max.maximumf(
                fx.Int32(remote_bits).bitcast(Float32))
            max_bits = local_max.bitcast(fx.Int32)
    leader_lane = lane & fx.Int32(~(group_lanes - 1))
    is_leader = (lane & fx.Int32(group_lanes - 1)) == fx.Int32(0)
    leader_e8m0 = _fp8_scale_for_leader(is_leader, local_max)
    e8m0 = fx.Int32(
        rocdl.ds_bpermute(T.i32, leader_lane * fx.Int32(4), leader_e8m0))
    block_scale = (e8m0 << fx.Int32(23)).bitcast(Float32)
    pk_ty = T.vec(2, T.i16)
    words = []
    for word in range_constexpr(VEC // 4):
        packed_word = fx.Vector.filled(2, 0, fx.Int16).ir_value()
        for pair in range_constexpr(2):
            v = word * 4 + pair * 2
            packed_word = rocdl.cvt_scalef32_pk_fp8_f32(
                pk_ty, packed_word,
                vals[v].ir_value(), vals[v + 1].ir_value(),
                block_scale.ir_value(), pair)
        words.append(fx.Vector(packed_word).bitcast(fx.Int32)[0])
    return words, e8m0, is_leader


def _fp8_encode8_quad(vals):
    """_fp8_encode8 for a block held by one lane quad, without LDS shuffles.

    The 4 lanes of a 32-column block are a DPP quad: two quad_perm max steps
    (xor 1, xor 2) give every lane the block max in registers, and every lane
    derives the same E8M0 itself (the formula of _fp8_scale_for_leader), so
    nothing is broadcast.  Bit-identical output; 0 ds_bpermute instead of 3.
    """
    local_max = fabs_f32(vals[0])
    for q in range_constexpr(1, len(vals)):
        local_max = local_max.maximumf(fabs_f32(vals[q]))
    for off in (1, 2):
        local_max = local_max.maximumf(fx.Float32(dpp_utils.dpp_xor_f32(local_max, off)))
    max_bits = local_max.bitcast(fx.Int32)
    working_bits = (local_max * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(fx.Int32)
    mantissa = working_bits & fx.Int32(0x7FFFFF)
    biased_exp = (working_bits >> fx.Int32(23)) & fx.Int32(0xFF)
    e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
    e8m0 = (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)
    e8m0 = (max_bits == fx.Int32(0)).select(fx.Int32(0), e8m0)
    block_scale = (e8m0 << fx.Int32(23)).bitcast(Float32)
    pk_ty = T.vec(2, T.i16)
    words = []
    for word in range_constexpr(len(vals) // 4):
        packed_word = fx.Vector.filled(2, 0, fx.Int16).ir_value()
        for pair in range_constexpr(2):
            v = word * 4 + pair * 2
            packed_word = rocdl.cvt_scalef32_pk_fp8_f32(
                pk_ty, packed_word,
                vals[v].ir_value(), vals[v + 1].ir_value(),
                block_scale.ir_value(), pair)
        words.append(fx.Vector(packed_word).bitcast(fx.Int32)[0])
    return words, e8m0


def _fp8_decode8(packed2, scale_e8m0):
    """Decode two i32 words (eight E4M3 bytes) and their E8M0 scale byte to Vector(8, f32).

    Follow moe_reduce.py:133-140. cvt_pk_f32_fp8 accepts one 32-bit source and a
    word selector, requiring four calls to decode two i32 words into eight f32 values.
    """
    scale_f32 = ((fx.Uint8(scale_e8m0).to(fx.Uint32).bitcast(fx.Int32))
                 << fx.Int32(23)).bitcast(Float32)
    _v2f32 = T.vec(2, T.f32)
    w = fx.Vector(packed2)
    words = (w[0], w[0], w[1], w[1])
    lanes = []
    for pi in range_constexpr(4):
        pair = fx.Vector(
            rocdl.cvt_pk_f32_fp8(res=_v2f32, src=words[pi], word_sel=bool(pi & 1))
        )
        lanes.append(pair[0] * scale_f32)
        lanes.append(pair[1] * scale_f32)
    return fx.Vector.from_elements(lanes, Float32)


def compile_stage2_node_combine(
    *,
    hidden: int,
    max_tokens: int,
    topk: int,
    rank: int,
    source_nodes: int = 2,
    gpus_per_node: int = 8,
    num_qp: int = 8,
    return_chunk_tokens: int = 16,
    rail_quant: str = "none",
    inbox_off: int,
    inbox_bytes: int,
    slot_mask_off: int,
    accumulator_off: int,
    accumulator_bytes: int,
    rx_off: int,
    rx_bytes: int,
    partial_ready_off: int,
    group_ready_off: int,
    consumed_off: int,
    arrival_off: int,
    s2_window_off: int,
    epoch_off: int,
    parity_planes: tuple,
    sdma: bool = False,
    threads: int = THREADS,
    token_ready: bool = False,
    rail_idx_off: int = 0,
    rail_idx_plane: int = 0,
    buffer_regions: tuple = (),
    gda_context_base: int = 0,
    lsa_peer_base: int = 0,
    gda_peer_stride: int = 1,
    gda_peer_lane: int = 0,
    gda_physical_width: int = 0,
    recv_overflow_off: int = 0,
    recv_overflow_plane: int = 0,
    forward_status_off: int = 0,
    p1dyn: int = 0,
):
    """Build kernel2's body for a 512-thread (8-wave) CTA.

    All *_off values are byte offsets relative to window local_ptr. Stage1 writes
    epoch_gate at epoch_off earlier on the same stream; read it for generation.
    Offsets refer to parity 0. Add each parity_planes size when generation & 1
    selects parity 1, so captured graph replays read the current generation/parity.
    parity_planes order: inbox, slot_mask, accumulator, rx, partial_ready,
    group_ready, consumed, arrival.
    """
    parity_planes = tuple(int(v) for v in parity_planes)
    RECV_STATUS = bool(recv_overflow_off)
    if RECV_STATUS and (not forward_status_off or not recv_overflow_plane):
        raise ValueError("receive overflow status needs both status and parity offsets")
    if RECV_STATUS and token_ready:
        raise NotImplementedError("receive overflow propagation needs fixed-order return readiness")
    _rail = RailGda(gda_context_base, peer_stride=gda_peer_stride, peer_lane=gda_peer_lane,
                    rank=rank, physical_width=gda_physical_width)
    lsa_peer_base = int(lsa_peer_base)
    if lsa_peer_base < 0 or lsa_peer_base % int(gpus_per_node):
        raise ValueError("LSA peer base must align to a logical GPU node")
    region_indices = {(stage, name): index for stage, name, index in buffer_regions}
    NODES = int(source_nodes)
    if NODES < 2 or not 0 <= int(rank) < NODES * int(gpus_per_node):
        raise ValueError("rank must belong to the Stage2 node topology")
    if NODES != 2 and token_ready:
        raise NotImplementedError("multi-node Stage2 uses fixed-order rail")
    if epoch_off <= 0 or len(parity_planes) != 8:
        raise ValueError("kernel2 needs the epoch_gate offset and eight parity_planes")

    if hidden <= 0 or hidden % 512:
        # Require divisibility by 512, not 256: one wave covers 64 lanes x 8 BF16 values.
        # Otherwise tail columns would go unwritten. The upstream ABI already requires
        # hidden in [1024,8192] divisible by 512; also reject invalid direct calls here.
        raise ValueError("hidden must be a positive multiple of 512")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    # Every *_off must be window-relative and include stage2_offset. Region-relative
    # offsets silently redirect inter-node writes, so reject them at compile time.
    for _name in ("inbox_off", "slot_mask_off", "accumulator_off", "rx_off",
                  "partial_ready_off", "group_ready_off"):
        if int(locals()[_name]) < int(s2_window_off):
            raise ValueError(
                f"{_name} 小于 s2_window_off,看起来是 region 相对偏移;"
                "kernel2 要的是相对 window local_ptr 的偏移")
    if int(num_qp) not in (1, 2, 4, 8):
        raise ValueError("num_qp must be one of 1,2,4,8")
    # The reference maps QP to wave. Extra waves idle when waves>QPs; otherwise
    # each wave handles num_qp//waves QPs sequentially. Both mappings require divisibility.
    THREADS = int(threads)
    if THREADS != 512:
        raise ValueError(f"kernel2 runs 512-thread (8-wave) CTAs, got {THREADS}")
    _waves = THREADS // 64
    if int(num_qp) < _waves or int(num_qp) % _waves:
        raise ValueError(
            f"num_qp({num_qp}) 必须是 wave 数({_waves}) 的整数倍")
    if int(consumed_off) < int(s2_window_off):
        raise ValueError(
            "consumed_off 小于 s2_window_off,看起来是 region 相对偏移")
    if int(arrival_off) < int(s2_window_off):
        raise ValueError(
            "arrival_off 小于 s2_window_off,看起来是 region 相对偏移")
    if return_chunk_tokens < 4:
        # return_group_ready has only max_tokens/4 slots; its granularity cannot be below four.
        raise ValueError("return_chunk_tokens must be >= 4")

    HIDDEN = int(hidden)
    MAX_TOKENS = int(max_tokens)
    TOPK = int(topk)
    CHUNK = int(return_chunk_tokens)
    # Use ceiling division: even CHUNK*TOPK < threads (for example, CHUNK=8) needs
    # one iteration. Bounds checks discard extra threads. Floor division previously
    # caused compilation failures when CHUNK changed.
    NUM_QP = int(num_qp)
    WAVES = THREADS // 64
    RECORD_BYTES = HIDDEN * 2               # One token's BF16 partial, without a header.
    # RECORD_BYTES describes rail PUT/GET bytes per token accumulator. Inbox rows
    # are per (token, topk slot), sized by kernel1 token_nbytes; these formats can
    # be quantized independently.
    # kernel1: row_base = slot * token_nbytes, token_nbytes = N_OUT + N_OUT//32
    if rail_quant not in ("none", "fp8_blockwise_1x32"):
        raise ValueError(
            f"rail_quant must be 'none' or 'fp8_blockwise_1x32' "
            f"(got {rail_quant!r})")
    RAIL_FP8 = rail_quant == "fp8_blockwise_1x32"
    if RAIL_FP8:
        if HIDDEN % 32:
            raise ValueError("fp8 rail 要求 hidden 能被 32 整除(e8m0 块大小)")
        # Quantization halves RECORD_BYTES per token for PUT/GET, reducing the rail's
        # line-rate payload cost.
        RECORD_BYTES = HIDDEN + HIDDEN // 32
        if RECORD_BYTES % 8:
            raise ValueError(
                f"rail 行宽 {RECORD_BYTES} 不是 8 的倍数,put 源地址会错位")
    INBOX_ROW_BYTES = (HIDDEN * 2)
    # Inbox bytes per plane; use separate descriptors when the two-plane inbox is >=2GiB.
    INBOX_PLANE_BYTES = MAX_TOKENS * TOPK * INBOX_ROW_BYTES
    INBOX_PER_PLANE = NODES * INBOX_PLANE_BYTES >= 1 << 31
    if INBOX_PLANE_BYTES >= 1 << 31:
        raise ValueError("inbox plane exceeds the 32-bit buffer-resource range")
    ACC_ROW_BYTES = RECORD_BYTES
    if INBOX_ROW_BYTES % 8:
        # VEC values per lane use one dwordx2/x4 load, requiring 8B-aligned row starts.
        raise ValueError(
            f"inbox 行宽 {INBOX_ROW_BYTES} 不是 8 的倍数,向量化 load 会错位")
    VEC = 8                                 # Eight BF16 values per lane = 16B.
    RED_BATCH = min(int(topk), 8)           # Outstanding top-k loads per reduction batch.
    RED_BATCHES = _ceil_div(int(topk), RED_BATCH)
    # Reduce units interleaved per wave step (see the reduce loop): at most 24
    # row loads in flight per wave (more intermittently ran far slower).
    RED_U = 4 if 4 * RED_BATCH <= 24 else 2
    # Combine units interleaved per wave step: NODES partial loads per unit, same 24 cap.
    CMB_U = max(1, min(4, 24 // NODES))
    CHUNKS_PER_WAVE = HIDDEN // (64 * VEC)  # One wave covers 512 columns.
    # Phase 1 assigns each (plane, token, hidden partition) to one wave.
    # HPARTS=CHUNKS_PER_WAVE gives exactly 512 columns per partition, avoiding
    # masked idle work. The old chunk mapping used four waves x two iterations
    # for seven useful slots, leaving one eighth idle.
    HPARTS = CHUNKS_PER_WAVE
    # [plane][chunk] completion counts identify the last wave to post the rail PUT.
    MAX_CHUNKS = _ceil_div(MAX_TOKENS, CHUNK)
    scratch = stage2_scratch_layout(NODES, MAX_TOKENS, CHUNK, NUM_QP)
    S_WQE, S_REQ, S_FINAL, S_CHUNK, S_P3 = (
        scratch[k] for k in ("wqe", "req", "final", "chunk", "p3"))
    S_SDMA_EPOCH = scratch["sdma_epoch"]

    node = int(rank) // int(gpus_per_node)
    REMOTE_NODES = tuple(n for n in range(NODES) if n != node)
    remote_node = REMOTE_NODES[0]
    local_plane = node
    remote_plane = remote_node
    RX_PEER_BYTES = int(rx_bytes) // (NODES - 1)
    GROUP_PEER_BYTES = parity_planes[5] // (NODES - 1)

    # Deferred credits: a generation sends its return_consumed acknowledgements
    # at the end but does not wait for the peers'; a sender instead checks the
    # peer's g-2 credit (same parity slot) right before overwriting that slot.
    CREDIT_ASYNC = not token_ready
    # Phase1 / Phase3 entry acquires drop only L1: within a launch no CU reads an
    # inbox, rail or accumulator line before its ready flag, and the launch acquire
    # already dropped older L2 lines, so a whole-L2 buffer_inv per CTA / chunk only
    # costs time.
    # With CREDIT_ASYNC the kernel no longer waits for its own credit puts to land:
    # the next generation's Phase1 posts and Phase2 reap on the same ordered QP
    # (ctx 0 -> peer) drain their completions.
    CREDIT_NOWAIT = CREDIT_ASYNC
    # Combine-tail paths:
    # QPDED: dedicated QP-owner CTAs (see the Phase 1 work split).
    QPDED = not token_ready
    # CRPAR: credits to the NODES-1 peers posted by one wave each (see
    # Finalization); serial on one wave when there are more peers than waves.
    CRPAR = NODES - 1 <= WAVES
    # Spin loops poll relaxed: a system-scope acquire load is a load plus an L2
    # invalidate (buffer_inv sc0 sc1) on every iteration; the g-2 credit only
    # orders our later RDMA put and S_FINAL is followed by an atomic.
    # Phase 1 puts different planes of a chunk on different CTAs (see the
    # Phase 1 work split).
    # CRDEF: deferred credits (see the start of k2_body), no Finalization.
    CRDEF = CREDIT_NOWAIT and not sdma
    # WRING: chunk workers ring their own puts (see the Phase 1 post). CRDEF
    # reuses the SDMA epoch scratch word (no SDMA) for its credits-posted stamp.
    WRING = not token_ready
    # L1S: Phase 3's completion counters only count; the s_waitcnt + barrier before them already
    # completed this CTA's stores, so they need no release (relaxed atomics).
    L1S = comm.UNCACHED_WINDOW
    # RQ_DPP (MEGAMOE_INTERNODE_RQ_DPP): the node partial's 1x32 block max by two DPP
    # quad steps and the E8M0 derived in every lane (_fp8_encode8_quad, bit-identical)
    # instead of three dependent ds_bpermute round trips per unit (_fp8_encode8).
    RQ_DPP = RAIL_FP8 and os.environ.get("MEGAMOE_INTERNODE_RQ_DPP", "1") != "0"
    # PREPOST (MEGAMOE_INTERNODE_PREPOST, WRING only): each QP owner posts its chunk's
    # remote-plane PUT and ready value (doorbell unrung) right after the arrival wait,
    # while the work CTAs reduce; the chunk's last reducer then only waits for that
    # post and rings. MORI's post is a ~10 us chain of dependent QP-state accesses
    # (12-09 ktrace t128: "combine post" 13.1 us after the reduce); the NIC reads the
    # source only after the doorbell, which still follows the chunk's release fence.
    # S_WQE[peer][qp] counts: owner posted (1), worker rang (2); Phase 2 resets it.
    PREPOST = WRING and os.environ.get("MEGAMOE_INTERNODE_PREPOST", "1") != "0"
    # CNT_RLX (MEGAMOE_INTERNODE_CNT_RLX): bookkeeping words without release/acquire.
    # The Phase 1 chunk-counter reset follows the chunk's release fence (a release store
    # repeated its buffer_wbl2 sc0 sc1); the Phase 2 S_WQE reset and, with CRDEF (no
    # finalization reads S_FINAL), the Phase 3 per-chunk / final counters only count
    # (as with L1S): the next generation reads them after the kernel boundary.
    CNT_RLX = os.environ.get("MEGAMOE_INTERNODE_CNT_RLX", "1") != "0"
    P3_RLX = L1S or (CNT_RLX and CRDEF)
    # CK_PAR (MEGAMOE_INTERNODE_CK_PAR, k2): Phase 3 chunk start polls the local-ready
    # word and the peers' group_ready words with back-to-back relaxed loads and
    # loops until all are current, instead of one spin per word (a second dependent
    # system-load round trip when the first word was late). Acquire unchanged.
    CK_PAR = os.environ.get("MEGAMOE_INTERNODE_CK_PAR", "0") != "0"
    # P1DYN=K (p1dyn=, fused part 1 only, NODES == 2): the remote-plane
    # reduce of part 1 is cut into slices of K CTA steps (K * WAVES * RED_U units of
    # one chunk) that CTAs claim from an agent counter as they reach the boundary,
    # instead of a fixed 1/n_cta share of every chunk per CTA. CTAs reach part 1 up to
    # one GEMM2 unit apart (t1024 ktrace: 49 us); with static shares every chunk waited
    # for its latest CTA. Each unit is still reduced by one wave in the same slot order,
    # so the output is bit-identical. Each slice counts one into the chunk counter; the
    # chunk's QP owner CTA polls it and posts (same fence / PREPOST / WRING chain).
    # The counter (scratch word S_P1C) is reset by the CTA whose claim returns the
    # last value of the call: every worker CTA claims until it gets an index past the
    # slices, exactly once past them, so that claim is the call's final access; the
    # next call's claims follow the kernel boundary (same argument as CNT_RLX).
    # Chosen on the host (select_p1dyn: tune row + split_local), passed as p1dyn=.
    P1DYN = int(p1dyn)
    if P1DYN < 0:
        raise ValueError("p1dyn must be >= 0")
    if token_ready or sdma or NODES != 2:
        P1DYN = 0  # see select_p1dyn
    P1_SLU = P1DYN * WAVES * RED_U                 # units per slice
    P1_SPC = _ceil_div(CHUNK * HPARTS, P1_SLU) if P1DYN else 0   # slices per full chunk
    S_P1C = scratch["final"] + 1
    if P1DYN and S_P1C >= scratch["chunk"]:
        raise ValueError("P1DYN claim word does not fit the scratch padding")
    _POLL64 = comm.load_i64_global_system_relaxed
    _POLL32 = comm.load_i32_global_system_relaxed
    kernel_name = (
        f"megamoe_k2_h{HIDDEN}_t{MAX_TOKENS}_k{TOPK}"
        + ("_cra" if CREDIT_ASYNC else "") + "_la" + ("_cnw" if CREDIT_NOWAIT else "")
        + ("_qd" if QPDED else "")
        + ("_crp" if CRPAR else "")
        + "_rp_pp"
        + ("_crd" if CRDEF else "")
        + ("_wr" if WRING else "")
        + ("_l1s" if L1S else "")
        + f"_qp{NUM_QP}_c{CHUNK}_w{WAVES}"
        # Include rail CQ CCQE polling mode in the kernel name, which is the FlyDSL cache key.
        + ("_ccqe" if _rail_ccqe() else "")
        + ("_qr8" if RAIL_FP8 else "")
        + ("_dq" if RQ_DPP else "")
        + ("_ppo" if PREPOST else "")
        + ("_crx" if CNT_RLX else "")
        + ("_ckp" if CK_PAR else "")
        + (f"_p1d{P1DYN}" if P1DYN else "")
        + f"_de{epoch_off}_" + "_".join(str(v) for v in parity_planes)

        # Layout offsets are part of the compiled-handle cache identity.
        + "_scratch" + "x".join(str(scratch[k]) for k in
                                  ("req", "sdma_epoch", "final", "chunk", "p3"))
        + ("_sd" if sdma else "") + (f"_ru{RED_U}" if RED_U > 1 else "") + f"_cu{CMB_U}"
        + ("_trf" if token_ready else "")  # token_ready implies sdma
        + ("_c1" if buffer_regions else "")
        + (f"_vl{gda_peer_stride}l{gda_peer_lane}b{lsa_peer_base}" if gda_peer_stride != 1 else "")
        + ("_recv_status_poster" if RECV_STATUS else "")
        + (f"_ctx{gda_context_base}" if gda_context_base else "")
        + (f"_n{NODES}_r{rank}" if NODES != 2 else "")
    )
    # Token-ready rail (fused remote-first only, see tr_layout): the remote
    # plane goes out in completion order, CHUNK tokens a batch, each batch
    # with its token ids; part 2 reduces only the local plane and combines
    # the partner's batches through those ids.
    TRC = bool(token_ready)
    if TRC and (INBOX_PER_PLANE or CHUNK < WAVES or not RAIL_FP8):
        raise ValueError("token_ready needs fp8 rail, one inbox descriptor and CHUNK >= waves")
    if TRC and (int(rail_idx_off) < int(s2_window_off) or int(rail_idx_plane) < 8 * MAX_TOKENS):
        raise ValueError("token_ready needs the rail_idx region")
    TRL2 = tr_layout(MAX_TOKENS, TOPK) if TRC else None
    RIDX_OFF, RIDX_PLANE = int(rail_idx_off), int(rail_idx_plane)

    # Token-ready addresses: the region table under separate buffers, else
    # window offset + parity plane from the single arena (as k2_body does).
    def _s2_local(arena_ptr, name, off, plane, par):
        if const_expr(bool(buffer_regions)):
            return region_local_address(arena_ptr, region_indices[2, name], par)
        return arena_ptr + fx.Int64(off) + par * fx.Int64(plane)

    def _s2_window(arena_win, arena_ptr, name, off, plane, par):
        if const_expr(bool(buffer_regions)):
            return region_window_address(arena_ptr, region_indices[2, name], par)
        return arena_win, fx.Int64(off) + par * fx.Int64(plane)

    def _tr_gen(arena_ptr):
        # Relaxed agent load of Stage1's epoch_gate (same stream); SGPR result.
        epoch_ptr = arena_ptr + fx.Int64(epoch_off)
        if const_expr(bool(buffer_regions)):
            epoch_ptr = region_local_address(arena_ptr, region_indices[1, "epoch_gate"], fx.Int64(0))
        gen = fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(
            comm.load_i64_global_agent_relaxed(epoch_ptr)).ir_value()))
        return gen, gen & fx.Int64(1)

    def _tr_words(arena_ptr, par):
        return _s2_local(arena_ptr, "plane_slot_arrived", arrival_off, parity_planes[7], par)

    # SDMA stage2 (fused remote-first only): kernel1's rows land packed in the
    # inbox; inv (in the arrival region, see compile_mega_moe_stage2) maps each
    # (plane, token, slot) to its row, and each node peer's copy engine signals
    # once after the remote half and once at the end of every forward.
    sdma = bool(sdma)
    if TRC and not sdma:
        raise ValueError("token_ready needs the SDMA stage2")
    SD_CTR_B, SD_INV_B = 128, 256
    SD_RB8 = HIDDEN + HIDDEN // 32  # FP8 row + E8M0 scales (see p2p_scatter_epilog)
    LOCAL_RANK = int(rank) % int(gpus_per_node)
    if sdma and 256 + NODES * MAX_TOKENS * TOPK * 4 > NODES * MAX_TOKENS * TOPK * 8:
        raise ValueError("inv does not fit the arrival region")

    # Device-function body: the fused stage2 kernel and the single kernel inline
    # it with a virtual block index and grid.
    @flyc.jit
    def k2_body(
        dev_comm: fx.Int64,
        arena_win: fx.Int64,
        arena_ptr: fx.Int64,
        arg_output_bf16: fx.Int64,
        arg_scratch: fx.Int64,
        local_tokens: fx.Int32,
        bx: fx.Int32,
        grid: fx.Int32,
        part=0,
        gen_value=None,
        p1_lds=None,
    ):
        if const_expr(sdma and part not in (1, 2)):
            raise ValueError("sdma kernel2 runs only as the fused parts 1 and 2")
        # P1DYN applies to part 1 only; its claim broadcast uses the LDS word the
        # boundary hook hands over (kernel1's probe word, dead once part 1 starts).
        P1D = bool(P1DYN) and part == 1
        if const_expr(P1D and p1_lds is None):
            raise ValueError("P1DYN needs the boundary hook's LDS word")
        tx = fx.Int32(gpu.thread_id("x"))
        wave = tx // fx.Int32(64)
        lane = tx % fx.Int32(64)


        # As in kernel1: relaxed load without buffer_inv; readfirstlane keeps the value in SGPRs.
        if const_expr(gen_value is None):
            generation, _par = _tr_gen(arena_ptr)
        else:
            # Single fused kernel: Stage1 handed the generation over in registers.
            generation = gen_value
            _par = generation & fx.Int64(1)
        inbox_ptr = _s2_local(arena_ptr, "plane_slot_inbox", inbox_off, parity_planes[0], _par)
        mask_ptr = _s2_local(arena_ptr, "node_dest_slot_mask", slot_mask_off, parity_planes[1], _par)
        accum_ptr = _s2_local(arena_ptr, "node_accumulator", accumulator_off, parity_planes[2], _par)
        rx_ptr = _s2_local(arena_ptr, "remote_partial_rx", rx_off, parity_planes[3], _par)
        ready_ptr = _s2_local(arena_ptr, "node_partial_ready", partial_ready_off, parity_planes[4], _par)
        group_ready_ptr = _s2_local(arena_ptr, "return_group_ready", group_ready_off, parity_planes[5], _par)
        credit_ptr = _s2_local(arena_ptr, "return_consumed", consumed_off, parity_planes[6], _par)
        arrival_ptr = _tr_words(arena_ptr, _par)
        rx_win, _rx_off = _s2_window(arena_win, arena_ptr, "remote_partial_rx", rx_off,
                                     parity_planes[3], _par)
        accumulator_win, _accumulator_off = _s2_window(arena_win, arena_ptr, "node_accumulator",
                                                       accumulator_off, parity_planes[2], _par)
        group_ready_win, _group_ready_off = _s2_window(arena_win, arena_ptr, "return_group_ready",
                                                       group_ready_off, parity_planes[5], _par)
        consumed_win, _consumed_off = _s2_window(arena_win, arena_ptr, "return_consumed",
                                                 consumed_off, parity_planes[6], _par)

        # This rank's Stage1 writes node_dest_slot_mask with local buffer_store
        # (stage1.py:891/:1487). kernel2 follows on the same rank and stream, with no
        # cross-GPU ordering dependency, so cache-bypassing system loads are unnecessary.
        # Previously both sites used load_i32_global_system_relaxed: once per (token,slot)
        # while waiting, repeating a token up to 16 times, and once per reduction unit,
        # for nearly 100,000 uncacheable reads.
        mask_rsrc = buffer_ops.create_buffer_resource_from_addr(
            mask_ptr, num_records_bytes=fx.Int32(NODES * MAX_TOKENS * 4))
        if const_expr(not INBOX_PER_PLANE):
            inbox_rsrc = buffer_ops.create_buffer_resource_from_addr(
                inbox_ptr, num_records_bytes=fx.Int32(inbox_bytes))
        accum_rsrc = buffer_ops.create_buffer_resource_from_addr(
            accum_ptr, num_records_bytes=fx.Int32(accumulator_bytes))
        rx_rsrc = buffer_ops.create_buffer_resource_from_addr(
            rx_ptr, num_records_bytes=fx.Int32(rx_bytes))
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_output_bf16, num_records_bytes=fx.Int32(MAX_TOKENS * HIDDEN * 2))

        total_chunks = _ceil_div_rt(local_tokens, fx.Int32(CHUNK))
        if const_expr(sdma):
            inv_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arrival_ptr + fx.Int64(SD_INV_B),
                num_records_bytes=fx.Int32(NODES * MAX_TOKENS * TOPK * 4))

        @flyc.jit
        def _wait_ready_relaxed(addr, expected):
            """Poll arrival flags with relaxed loads; the caller acquires once after its barrier.

            CCO wait_ready acquires and invalidates L2 on every poll. Batched waits check
            many flags per chunk, repeated by several CTAs, usually finding them ready.
            Avoid those invalidations.
            """
            word = fx.Int64(comm.load_i64_global_system_relaxed(addr))
            while word < expected:
                word = fx.Int64(comm.load_i64_global_system_relaxed(addr))

        @flyc.jit
        def _node_recv_overflow():
            # Stage1 reservations are final once all local GEMM2 arrival
            # releases have been acquired. Only the rail poster waves and
            # CTA0's final status writer need this immutable node-wide vote.
            overflow = fx.Int32(0)
            for _p in range_constexpr(int(gpus_per_node)):
                if const_expr(bool(buffer_regions)):
                    overflow_ptr = region_lsa_address(
                        arena_ptr, region_indices[1, "recv_overflow"], _par,
                        fx.Int32(lsa_peer_base + _p),
                    )
                else:
                    overflow_ptr = fx.Int64(
                        cco.Window(arena_win).lsa_ptr(
                            fx.Int32(_p),
                            fx.Int64(recv_overflow_off)
                            + _par * fx.Int64(recv_overflow_plane),
                        )
                    )
                flag = fx.Int32(comm.load_i32_global_system_relaxed(overflow_ptr))
                flag = fx.Int32(rocdl.readfirstlane(T.i32, flag.ir_value()))
                overflow = overflow | (
                    flag != fx.Int32(0)
                ).select(fx.Int32(1), fx.Int32(0))
            return overflow

        # Phase 1: reduce and post WQEs.
        # Reduce the remote plane first and ring its rail as soon as it is posted,
        # overlapping transfer with local-plane reduction. G CTAs share each chunk
        # and report completion once per CTA, preserving memory-operation overlap.
        # Per-unit waits would serialize this bandwidth path.
        _PLANES = REMOTE_NODES + (local_plane,)
        _rail_req = fx.Int64(0)
        # Every node peer's kernel1 publishes once, at its end (word = its
        # local rank).  Poll relaxed, acquire once.  part 1 (fused stage2,
        # remote-first kernel1) needs only the remote-source half, which is
        # published at words 8 + local rank.
        # part 0: the whole kernel2; part 1: remote plane + ring; part 2: rest.
        _flag0 = int(gpus_per_node) if part == 1 else 0
        if const_expr(CRDEF and part != 2):  # noqa: SIM102 (preserve staged DSL guards)
            # Deferred credits: generation g-1's return_consumed acknowledgements
            # go out here instead of at the end of g-1. A peer reads them only
            # before its g+1 puts into the same parity slot; CTA0 (QP owner 0)
            # posts them on ctx 0 without a doorbell, and its Phase 1 ring of
            # each remote plane on ctx 0 releases them ahead of this
            # generation's ready values, which the peer waits for before g+1.
            if bx == fx.Int32(0):
                _pv = fx.Int64(1) - _par
                _cr_win = arena_win
                _cr_off = fx.Int64(consumed_off) + _pv * fx.Int64(parity_planes[6])
                if const_expr(bool(buffer_regions)):
                    _cr_win, _cr_off = region_window_address(
                        arena_ptr, region_indices[2, "return_consumed"], _pv)
                for _peer_index in range_constexpr(NODES - 1):
                    if wave == fx.Int32(_peer_index % WAVES):
                        _peer_node = REMOTE_NODES[_peer_index]
                        _destination_index = node - int(node > _peer_node)
                        _rail.put_value(dev_comm, fx.Int32(0), fx.Int32(_peer_node),
                                        _cr_win, _cr_off + fx.Int64(_destination_index * 8),
                                        generation - fx.Int64(1), aggregate=True)
                gpu.barrier()
                if const_expr(WRING):  # noqa: SIM102 (preserve staged DSL guards)
                    # Credits posted (see WRING): ctx-0 chunk workers may ring now.
                    if tx == fx.Int32(0):
                        comm.store_i32_global_system_relaxed(
                            arg_scratch + fx.Int64(S_SDMA_EPOCH * 4), fx.Int32(generation))
        if const_expr(TRC and part != 1):  # noqa: SIM102
            if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
                _tr_owner_step(dev_comm, arena_win, arena_ptr, _par, generation, arrival_ptr,
                               local_tokens, bx, lane, drain=True)
        ktrace.range_push("wait:s2 arrival", fx.Int32(part))
        if tx == fx.Int32(0):
            for _p in range_constexpr(int(gpus_per_node)):
                _wait_ready_relaxed(arrival_ptr + fx.Int64((_flag0 + _p) * 8), generation)
            if const_expr(sdma):
                # The flags cover inv, our own rows and any row a peer stored
                # directly; the copy-engine signal covers the rows it moved.
                # Forwards finished so far.  CTA 0 advances it only after
                # FINAL_DONE, which every kernel2 CTA feeds after both of its
                # waits, so both parts of every CTA read this forward's value.
                _epoch = fx.Int32(comm.load_i32_global_system_relaxed(
                    arg_scratch + fx.Int64(S_SDMA_EPOCH * 4)))
                _sd = cco.DevComm(
                    region_local_dev_comm(arena_ptr, len(buffer_regions))
                    if buffer_regions else dev_comm).sdma()
                _want = fx.Int64(_epoch) * fx.Int64(2) + fx.Int64(part)
                for _p in range_constexpr(int(gpus_per_node)):
                    if const_expr(_p != LOCAL_RANK):
                        _wait_ready_relaxed(
                            fx.Int64(_sd.signal_slot(fx.Int32(_p), fx.Int32(0))), _want)
        gpu.barrier()
        _invalidate_l1()
        ktrace.range_pop()
        return_generation = generation
        if const_expr(RECV_STATUS):
            return_generation = generation * fx.Int64(2)
        # Work CTAs for the Phase 1 / Phase 3 reductions. With QPDED the NUM_QP
        # QP-owner CTAs only wait for WQEs, ring and reap: as workers they posted
        # a group-ready value and flushed after every remote plane on their own
        # critical path and finished Phase 3 after the rest.
        wbx, wgrid = bx, grid
        is_worker = fx.Int32(1) == fx.Int32(1)
        if const_expr(QPDED):
            _qd = (grid - fx.Int32(NUM_QP)) >= total_chunks
            wgrid = _qd.select(grid - fx.Int32(NUM_QP), grid)
            wbx = _qd.select(bx - fx.Int32(NUM_QP), bx)
            is_worker = wbx >= fx.Int32(0)
        ck_local = is_worker.select(wbx % total_chunks, total_chunks)
        sub = wbx // total_chunks
        n_cta = (wgrid - ck_local + total_chunks - fx.Int32(1)) // total_chunks
        # The rewriter needs range_constexpr to reach nested runtime loops.
        _PIS = {0: tuple(range(NODES)), 1: tuple(range(NODES - 1)),
                2: (NODES - 1,)}[part]
        # Each work CTA reduces one (plane, chunk) pair instead of every
        # plane of its chunk in turn, so the planes go out together and each
        # CTA pays one reduce/fence/count round instead of len(_PIS) of them.
        # my_pi -1: every plane (serial; also the fallback below len(_PIS)
        # work CTAs per chunk).
        my_pi = fx.Int32(-1)
        _wring = fx.Int32(1) == fx.Int32(0)
        if const_expr(WRING):
            _wring = total_chunks <= fx.Int32(NUM_QP)
        if const_expr(len(_PIS) > 1):
            _pairs = total_chunks * fx.Int32(len(_PIS))
            _pp = wgrid >= _pairs
            _pair = wbx % _pairs
            my_pi = _pp.select(_pair // total_chunks, fx.Int32(-1))
            ck_local = is_worker.select(_pp.select(_pair % total_chunks, ck_local), total_chunks)
            sub = _pp.select(wbx // _pairs, sub)
            n_cta = _pp.select((wgrid - _pair + _pairs - fx.Int32(1)) // _pairs, n_cta)
        ktrace.range_push("S2 phase1", fx.Int32(part))
        for _pii in range_constexpr(len(_PIS)):
          _pi = _PIS[_pii]
          plane = _PLANES[_pi]
          peer_index = plane - int(plane > node)
          destination_peer_index = node - int(node > plane)
          if const_expr(INBOX_PER_PLANE):
              # At mtpr>4096, the full inbox exceeds i32 num_records and masked out-of-range
              # reads stop returning zero. Use one descriptor per plane with plane-local token indices.
              inbox_rsrc_p = buffer_ops.create_buffer_resource_from_addr(
                  inbox_ptr + fx.Int64(plane * INBOX_PLANE_BYTES),
                  num_records_bytes=fx.Int32(INBOX_PLANE_BYTES))
          if const_expr(PREPOST and plane != local_plane):  # noqa: SIM102
              # The QP owner posts chunk bx's PUT + ready value (see PREPOST). With
              # WRING chunk ck rides QP ck, so owner bx has at most chunk bx.
              if _wring & (bx < fx.Int32(NUM_QP)) & (bx < total_chunks) & (wave == fx.Int32(0)):
                  _pfirst = bx * fx.Int32(CHUNK)
                  _ptok = _min_rt(fx.Int32(CHUNK), local_tokens - _pfirst)
                  _povf = fx.Int32(0)
                  if const_expr(RECV_STATUS):
                      _povf = _node_recv_overflow()
                  _rail.put(dev_comm, bx, fx.Int32(plane),
                      rx_win,
                      _rx_off
                      + fx.Int64(destination_peer_index * RX_PEER_BYTES)
                      + fx.Int64(_pfirst) * fx.Int64(RECORD_BYTES),
                      accumulator_win,
                      _accumulator_off
                      + fx.Int64(plane * MAX_TOKENS) * fx.Int64(RECORD_BYTES)
                      + fx.Int64(_pfirst) * fx.Int64(RECORD_BYTES),
                      fx.Int64(_ptok) * fx.Int64(RECORD_BYTES),
                      aggregate=True)
                  _rail.put_value(
                      dev_comm, bx, fx.Int32(plane), group_ready_win,
                      _group_ready_off + fx.Int64(destination_peer_index * GROUP_PEER_BYTES)
                      + fx.Int64(bx) * fx.Int64(8),
                      return_generation + fx.Int64(_povf), aggregate=True)
                  # Publish the posted QP state to the ringing CTA (another XCD).
                  comm.fence_system_release()
                  if lane == fx.Int32(0):
                      comm.atomic_add_agent(
                          arg_scratch
                          + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                          + fx.Int64(bx) * fx.Int64(4),
                          fx.Int32(1))
          # Keep a typed runtime range so branch rewriting preserves the loop.
          ck_start = ck_local
          if const_expr(len(_PIS) > 1):
              ck_start = ((my_pi < fx.Int32(0)) | (my_pi == fx.Int32(_pii))).select(
                  ck_local, total_chunks)

          def _p1_post(ck, cnt_idx):
              # The chunk's rail post (wave 0 of the CTA that saw its count complete; with
              # P1DYN the chunk's QP owner). ck_first / ck_tok as in _p1_chunk.
              ck_first = ck * fx.Int32(CHUNK)
              ck_tok = _min_rt(fx.Int32(CHUNK), local_tokens - ck_first)
              # Publish the whole chunk to the NIC with one system fence.
              ktrace.range_push("S2 combine post", fx.Int32(plane * 64) + ck)
              comm.fence_system_release()
              if lane == fx.Int32(0):
                  if const_expr(CNT_RLX):
                      comm.store_i32_global_system_relaxed(
                          arg_scratch + fx.Int64(cnt_idx) * fx.Int64(4), fx.Int32(0))
                  else:
                      comm.store_i32_system(
                          arg_scratch, cnt_idx, fx.Int32(0))
                  # Phase 3 reads only the chunk's first token.
                  # Use a relaxed store: the preceding fence already wrote back data;
                  # a release store would issue buffer_wbl2 again.
                  comm.store_i64_global_system_relaxed(
                      ready_ptr
                      + fx.Int64(fx.Int32(plane * MAX_TOKENS) + ck_first)
                      * fx.Int64(8), generation)
              if const_expr(plane != local_plane):
                  if const_expr(CREDIT_ASYNC):  # noqa: SIM102 (preserve staged DSL guards)
                      # The peer must have consumed generation g-2 from this
                      # parity slot before this put overwrites it.
                      ktrace.range_push("wait:s2 return credit", fx.Int32(plane * 64) + ck)
                      if lane == fx.Int32(0):
                          _wait_ready_relaxed(credit_ptr + fx.Int64(peer_index * 8),
                                              generation - fx.Int64(2))
                      ktrace.range_pop()
                  _qp = ck % fx.Int32(NUM_QP)
                  _pre = fx.Int32(1) == fx.Int32(0)
                  if const_expr(PREPOST):
                      _pre = _wring
                  _prei = _pre.select(fx.Int32(1), fx.Int32(0))
                  if _prei != fx.Int32(0):
                      # PREPOST: the owner posted this chunk's PUT and ready value
                      # (after CRDEF's credits on QP 0); wait for that, then ring.
                      if lane == fx.Int32(0):
                          _pw = (arg_scratch
                                 + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                                 + fx.Int64(_qp) * fx.Int64(4))
                          _pv = fx.Int32(comm.load_i32_global_system_relaxed(_pw))
                          while _pv < fx.Int32(1):
                              _pv = fx.Int32(comm.load_i32_global_system_relaxed(_pw))
                      comm.fence_system_acquire()  # the owner's QP state, as the owner's reap does
                      _rail.flush_async(dev_comm, _qp, fx.Int32(plane))
                  if _prei == fx.Int32(0):
                      _rail.put(dev_comm, _qp, fx.Int32(plane),
                          rx_win,
                          _rx_off
                          + fx.Int64(destination_peer_index * RX_PEER_BYTES)
                          + fx.Int64(ck_first) * fx.Int64(RECORD_BYTES),
                          accumulator_win,
                          _accumulator_off
                          + fx.Int64(plane * MAX_TOKENS)
                          * fx.Int64(RECORD_BYTES)
                          + fx.Int64(ck_first) * fx.Int64(RECORD_BYTES),
                          fx.Int64(ck_tok) * fx.Int64(RECORD_BYTES),
                          aggregate=True)
                  ktrace.mark("S2 put", fx.Int32(plane * 64) + ck)
                  if const_expr(WRING):  # noqa: SIM102 (preserve staged DSL guards)
                      # This chunk's ready value right behind its data on
                      # the same QP, and the doorbell now rather than when
                      # the QP owner gets to it. Only with one chunk per QP
                      # and plane: no other post on the QP is in flight
                      # (CALLER_ORDERED contract), except CRDEF's credits
                      # on ctx 0, which CTA0 stamps as posted.
                      if _wring & (_prei == fx.Int32(0)):
                          _ovf = fx.Int32(0)
                          if const_expr(RECV_STATUS):
                              _ovf = _node_recv_overflow()
                          _rail.put_value(
                              dev_comm, _qp, fx.Int32(plane), group_ready_win,
                              _group_ready_off + fx.Int64(destination_peer_index * GROUP_PEER_BYTES)
                              + fx.Int64(ck) * fx.Int64(8),
                              return_generation + fx.Int64(_ovf), aggregate=True)
                          if const_expr(CRDEF):  # noqa: SIM102 (preserve staged DSL guards)
                              if (_qp == fx.Int32(0)) & (lane == fx.Int32(0)):
                                  ktrace.range_push("wait:s2 crdef stamp", fx.Int32(plane * 64) + ck)
                                  _cs = fx.Int32(comm.load_i32_global_system_relaxed(
                                      arg_scratch + fx.Int64(S_SDMA_EPOCH * 4)))
                                  while _cs != fx.Int32(generation):
                                      _cs = fx.Int32(comm.load_i32_global_system_relaxed(
                                          arg_scratch + fx.Int64(S_SDMA_EPOCH * 4)))
                                  ktrace.range_pop()
                          _rail.flush_async(dev_comm, _qp, fx.Int32(plane))
                          ktrace.mark("S2 ring", fx.Int32(plane * 64) + ck)
                  fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                  ktrace.mark("S2 post", fx.Int32(plane * 64) + ck)
                  if lane == fx.Int32(0):
                      comm.atomic_add_agent(
                          arg_scratch
                          + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                          + fx.Int64(_qp) * fx.Int64(4),
                          fx.Int32(1))
              ktrace.range_pop()

          def _p1_chunk(ck, n_cta, dyn_s=None):
              # One chunk share: static (this CTA's 1/n_cta interleaved share; n_cta
              # completion counts) or, with P1DYN, slice dyn_s of chunk ck (n_cta =
              # the chunk's slice count). Returns the next claimed slice (P1DYN).
              ck_first = ck * fx.Int32(CHUNK)
              ck_tok = _min_rt(fx.Int32(CHUNK), local_tokens - ck_first)
              ktrace.range_push("S2 p1 reduce", fx.Int32(plane * 64) + ck)
              if const_expr(dyn_s is None):
                  unit0 = sub * fx.Int32(WAVES) + wave
                  ustep = n_cta * fx.Int32(WAVES)
              else:
                  # Slice dyn_s = one contiguous P1_SLU-unit range; wave w takes
                  # units w, w + WAVES, ... (RED_U per step, P1DYN steps).
                  unit0 = dyn_s * fx.Int32(P1_SLU) + wave
                  ustep = fx.Int32(WAVES)
              ulo = fx.Int32(0)
              uhi = ck_tok * fx.Int32(HPARTS)
              if const_expr(dyn_s is not None):
                  uhi = _min_rt(uhi, (dyn_s + fx.Int32(1)) * fx.Int32(P1_SLU))
              # RED_U units per wave per step, interleaved: their slot masks,
              # then their inv words, then their rows go out together, so the
              # three dependent loads of a unit are paid once per RED_U units.
              for u in range(ulo + unit0, uhi, ustep * fx.Int32(RED_U)):
                  _ok_u, _tok, _tix, _col, _sm, _tot = [], [], [], [], [], []
                  for _j in range_constexpr(RED_U):
                      uj = u + fx.Int32(_j) * ustep
                      okj = uj < uhi
                      ujc = okj.select(uj, u)  # a valid unit; its work is masked off
                      token = ck_first + ujc // fx.Int32(HPARTS)
                      hpart = ujc - (ujc // fx.Int32(HPARTS)) * fx.Int32(HPARTS)
                      _ok_u.append(okj)
                      _tok.append(token)
                      _tix.append(fx.Int32(plane * MAX_TOKENS) + token)
                      _col.append((hpart * fx.Int32(64) + lane) * fx.Int32(VEC))
                  # One lane-parallel load for the RED_U slot masks (lane j reads
                  # unit j's), then readlane: as RED_U uniform loads LLVM
                  # readfirstlane'd each at once, 4 serial vmcnt(0) round trips
                  # (t1024 ISA).
                  _ltix = _tix[0]
                  for _j in range_constexpr(1, RED_U):
                      _ltix = (lane == fx.Int32(_j)).select(_tix[_j], _ltix)
                  _mv = fx.Int32(buffer_ops.buffer_load(mask_rsrc, _ltix, vec_width=1, dtype=T.i32))
                  for _j in range_constexpr(RED_U):
                      _sm.append(_ok_u[_j].select(
                          fx.Int32(rocdl.readlane(T.i32, _mv.ir_value(), _j)), fx.Int32(0)))
                      _tot.append(fx.Vector.filled(VEC, 0.0, Float32))
                  # Follow MegaMoEv2's pipeline (intranode_kernel.py:1010-1085): issue loads into
                  # a list before accumulation, using masks rather than branches for validity.
                  # buffer_load(mask=) maps invalid offsets to 0x7FFFFFFF, returning zero through
                  # hardware bounds checks. Issue RED_BATCH slots per unit and accumulate before
                  # the next batch. Loading all TOPK at once held 64 VGPRs of values, taking
                  # kernel2 to 117 VGPRs and reducing fused Stage2 occupancy below kernel1's
                  # five CTAs per CU.
                  for _rb in range_constexpr(RED_BATCHES):
                      if const_expr(sdma):
                          # inv first for the whole batch, then the rows.
                          _oks, _recs = [], []
                          for _j in range_constexpr(RED_U):
                              _oj, _rj_l = [], []
                              for _rj in range_constexpr(RED_BATCH):
                                  slot = _rb * RED_BATCH + _rj
                                  if const_expr(slot < TOPK):
                                      ok = ((_sm[_j] >> fx.Int32(slot))
                                            & fx.Int32(1)) != fx.Int32(0)
                                      _oj.append(ok)
                                      _rj_l.append(fx.Int32(buffer_ops.buffer_load(
                                          inv_rsrc, _tix[_j] * fx.Int32(TOPK) + fx.Int32(slot),
                                          vec_width=1, dtype=T.i32, mask=ok)))
                              _oks.append(_oj)
                              _recs.append(_rj_l)
                          # Rows are FP8 + E8M0 (SD_RB8 bytes); a masked load
                          # reads 0, which decodes to 0.
                          _pk, _sc = [], []
                          for _j in range_constexpr(RED_U):
                              _pj, _cj = [], []
                              for _k in range_constexpr(len(_oks[_j])):
                                  _rec = _recs[_j][_k]
                                  if const_expr(TRC):
                                      _rec = _rec & fx.Int32(0x0FFFFFFF)
                                  if const_expr(INBOX_PER_PLANE):
                                      # One-row descriptor: the packed row index can
                                      # pass the i32 byte range.  The row is
                                      # wave-uniform (one token-slot per wave).
                                      _ru = fx.Int32(rocdl.readfirstlane(T.i32, _rec.ir_value()))
                                      _row_rsrc = buffer_ops.create_buffer_resource_from_addr(
                                          inbox_ptr + fx.Int64(_ru) * fx.Int64(SD_RB8),
                                          num_records_bytes=fx.Int32(SD_RB8))
                                      _b0 = fx.Int32(0)
                                  else:
                                      _row_rsrc = inbox_rsrc
                                      _b0 = _rec * fx.Int32(SD_RB8)
                                  _pj.append(buffer_ops.buffer_load(
                                      _row_rsrc, (_b0 + _col[_j]) // fx.Int32(4),
                                      vec_width=2, dtype=T.i32, mask=_oks[_j][_k]))
                                  _cj.append(buffer_ops.buffer_load(
                                      _row_rsrc, _b0 + fx.Int32(HIDDEN) + _col[_j] // fx.Int32(32),
                                      vec_width=1, dtype=T.i8, mask=_oks[_j][_k]))
                              _pk.append(_pj)
                              _sc.append(_cj)
                          for _j in range_constexpr(RED_U):
                              for _k in range_constexpr(len(_pk[_j])):
                                  _tot[_j] = _tot[_j] + _fp8_decode8(
                                      _pk[_j][_k],
                                      _sc[_j][_k])
                      else:
                          vals = []
                          for _j in range_constexpr(RED_U):
                              _vj = []
                              for _rj in range_constexpr(RED_BATCH):
                                  slot = _rb * RED_BATCH + _rj
                                  if const_expr(slot < TOPK):
                                      ok = ((_sm[_j] >> fx.Int32(slot))
                                            & fx.Int32(1)) != fx.Int32(0)
                                      if const_expr(INBOX_PER_PLANE):
                                          rec = (_tok[_j] * fx.Int32(TOPK)
                                                 + fx.Int32(slot))
                                          src = rec * fx.Int32(HIDDEN) + _col[_j]
                                          _vj.append(buffer_ops.buffer_load(
                                              inbox_rsrc_p, src // fx.Int32(2),
                                              vec_width=4, dtype=T.i32, mask=ok))
                                      else:
                                          rec = (_tix[_j] * fx.Int32(TOPK)
                                                 + fx.Int32(slot))
                                          src = rec * fx.Int32(HIDDEN) + _col[_j]
                                          _vj.append(buffer_ops.buffer_load(
                                              inbox_rsrc, src // fx.Int32(2),
                                              vec_width=4, dtype=T.i32, mask=ok))
                              vals.append(_vj)
                          for _j in range_constexpr(RED_U):
                              for _v in vals[_j]:
                                  _tot[_j] = _tot[_j] + fx.Vector(_v).bitcast(
                                      BFloat16).to(Float32)
                      if const_expr(_rb + 1 < RED_BATCHES):
                          rocdl.sched_barrier(0)
                  # Keep the default accumulator store policy. An sc0|sc1 write-through
                  # variant (avoiding the per-chunk fence_system_release L2 writeback) gave
                  # no meaningful gain and was removed.
                  for _j in range_constexpr(RED_U):
                      totals = _tot[_j]
                      token_index = _tix[_j]
                      col = _col[_j]
                      # Both planes use comm_quant's format. The local partial
                      # is quantized too, even when all routes stay on this node.
                      if const_expr(RAIL_FP8):
                          _vals = [fx.Float32(totals[i])
                                   for i in range_constexpr(VEC)]
                          if const_expr(RQ_DPP):
                              _w, _e8m0 = _fp8_encode8_quad(_vals)
                              _is_ldr = (lane & fx.Int32(3)) == fx.Int32(0)
                          else:
                              _w, _e8m0, _is_ldr = _fp8_encode8(_vals, lane, VEC=VEC)
                          _abyte = (token_index * fx.Int32(ACC_ROW_BYTES) + col)
                          buffer_ops.buffer_store(
                              fx.Vector.from_elements(_w, fx.Int32),
                              accum_rsrc, _abyte // fx.Int32(4),
                              mask=_ok_u[_j])
                          # Mask the scale-byte store rather than branching, avoiding divergence and an exec-mask round trip.
                          buffer_ops.buffer_store(
                              _e8m0.to(fx.Int8), accum_rsrc,
                              token_index * fx.Int32(ACC_ROW_BYTES)
                              + fx.Int32(HIDDEN) + col // fx.Int32(32),
                              mask=_is_ldr & _ok_u[_j])
                      if const_expr(not RAIL_FP8):
                          out = fx.Vector.from_elements(
                              [fx.Float32(totals[i])
                               for i in range_constexpr(VEC)],
                              Float32,
                          ).to(BFloat16).bitcast(fx.Int32)
                          buffer_ops.buffer_store(
                              out, accum_rsrc,
                              (token_index * fx.Int32(HIDDEN) + col)
                              // fx.Int32(2),
                              mask=_ok_u[_j])
              # Token-segment mode gives this CTA a contiguous byte range for its PUT.
              # Drain this CTA's stores before its acq_rel arrival. The last arrival observes
              # every partial before posting the chunk's WQE.
              _p1_next = None
              if const_expr(dyn_s is not None):
                  # Claim the next slice now: the drain below covers its round trip.
                  _p1n = fx.Int32(0)
                  if tx == fx.Int32(0):
                      _p1n = comm.atomic_add_agent_deferred(_p1_ctr, fx.Int32(1))
              fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
              gpu.barrier()
              ktrace.range_pop()
              if const_expr(dyn_s is not None):
                  # Every wave read the previous claim before the barrier above.
                  if tx == fx.Int32(0):
                      _p1_publish(_p1n)
                  gpu.barrier()
                  _p1_next = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(p1_lds).ir_value()))
                  # Wave 0 counts / posts below while waves 1.. start the next slice;
                  # the next slice's barrier joins them before the LDS word is reused.
              cnt_idx = fx.Int32(S_CHUNK + plane * MAX_CHUNKS) + ck
              if const_expr(dyn_s is not None):
                  # P1DYN: count only; the chunk's QP owner (owner loop below)
                  # posts it, so no reducer holds a claimed slice through a post.
                  if tx == fx.Int32(0):
                      comm.atomic_add_agent_acq_rel(
                          arg_scratch + fx.Int64(cnt_idx) * fx.Int64(4), fx.Int32(1))
              else:
                  if wave == fx.Int32(0):
                      prev = fx.Int32(0)
                      if lane == fx.Int32(0):
                          prev = fx.Int32(comm.atomic_add_agent_acq_rel(
                              arg_scratch + fx.Int64(cnt_idx) * fx.Int64(4),
                              fx.Int32(1)))
                      # prev is valid only in lane0. Broadcast it so the entire wave enters the
                      # following branch together; PUT is a warp-level collective.
                      prev = fx.Int32(rocdl.readfirstlane(T.i32, prev.ir_value()))
                      if (prev + fx.Int32(1)) == n_cta:
                          _p1_post(ck, cnt_idx)
              return _p1_next

          if const_expr(P1D):
              # Dynamic part 1 (see P1DYN): slices g in [0, _p1_tot), chunk-major,
              # P1_SPC per full chunk (only the last chunk may be partial).
              _p1_ctr = arg_scratch + fx.Int64(S_P1C * 4)
              _p1_ltok = local_tokens - (total_chunks - fx.Int32(1)) * fx.Int32(CHUNK)
              _p1_tot = (total_chunks > fx.Int32(0)).select(
                  (total_chunks - fx.Int32(1)) * fx.Int32(P1_SPC)
                  + _ceil_div_rt(_p1_ltok * fx.Int32(HPARTS), fx.Int32(P1_SLU)),
                  fx.Int32(0))
              # Each of the wgrid workers claims until its first index >= _p1_tot.
              _p1_lastv = _p1_tot + wgrid - fx.Int32(1)

              def _p1_publish(nx):
                  # Thread 0 of a worker: the call's final claim resets the counter
                  # for the next call; then broadcast the claim.
                  if nx == _p1_lastv:
                      comm.store_i32_global_system_relaxed(_p1_ctr, fx.Int32(0))
                  fx.ptr_store(nx, p1_lds)

              if tx == fx.Int32(0):
                  _p1g0 = _p1_tot  # non-workers (QP owners) take no slice
                  if is_worker:
                      _p1g0 = fx.Int32(comm.atomic_add_agent(_p1_ctr, fx.Int32(1)))
                      if _p1g0 == _p1_lastv:
                          comm.store_i32_global_system_relaxed(_p1_ctr, fx.Int32(0))
                  fx.ptr_store(_p1g0, p1_lds)
              gpu.barrier()
              _p1g = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(p1_lds).ir_value()))
              while _p1g < _p1_tot:
                  _p1ck = _p1g // fx.Int32(P1_SPC)
                  _p1s = _p1g - _p1ck * fx.Int32(P1_SPC)
                  _p1ct = _min_rt(fx.Int32(CHUNK), local_tokens - _p1ck * fx.Int32(CHUNK))
                  _p1g = _p1_chunk(_p1ck,
                                   _ceil_div_rt(_p1ct * fx.Int32(HPARTS), fx.Int32(P1_SLU)),
                                   dyn_s=_p1s)
              # QP owner bx posts its chunks (bx, bx + NUM_QP, ...) once every slice is
              # counted: relaxed poll, then a system acquire (the counter's acq_rel adds
              # form one release sequence, as the last reducer's acq_rel add read it),
              # then the unchanged post (system release fence before the NIC reads).
              # Under QPDED the owners take no slice, else they finish theirs first.
              _p1own = (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0))
              if _p1own:
                  for ck in range(bx, total_chunks, fx.Int32(NUM_QP)):
                      cnt_idx = fx.Int32(S_CHUNK + plane * MAX_CHUNKS) + ck
                      _oct = _min_rt(fx.Int32(CHUNK), local_tokens - ck * fx.Int32(CHUNK))
                      _own = _ceil_div_rt(_oct * fx.Int32(HPARTS), fx.Int32(P1_SLU))
                      ktrace.range_push("wait:s2 p1 owner", fx.Int32(plane * 64) + ck)
                      if lane == fx.Int32(0):
                          _cw = arg_scratch + fx.Int64(cnt_idx) * fx.Int64(4)
                          _cv = fx.Int32(comm.load_i32_global_system_relaxed(_cw))
                          while _cv < _own:
                              _cv = fx.Int32(comm.load_i32_global_system_relaxed(_cw))
                      comm.fence_system_acquire()
                      ktrace.range_pop()
                      _p1_post(ck, cnt_idx)
          else:
              for ck in range(ck_start, total_chunks, total_chunks):
                  _p1_chunk(ck, n_cta)
          if const_expr(plane != local_plane):  # noqa: SIM102
            # One CTA's wave0 per QP rings it once all its WQEs are posted.
            # QPs are independent; this needs no CTA barrier.
            if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
              _want = _max_rt(
                  (total_chunks - bx + fx.Int32(NUM_QP - 1))
                  // fx.Int32(NUM_QP), fx.Int32(0))
              if const_expr(PREPOST):
                  # Its own post (see PREPOST) counts one.
                  _want = _want + (_wring & (_want > fx.Int32(0))).select(fx.Int32(1), fx.Int32(0))
              _posted = fx.Int32(comm.load_i32_global_system_relaxed(
                  arg_scratch + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                  + fx.Int64(bx) * fx.Int64(4)))
              ktrace.range_push("wait:s2 wqe posted", fx.Int32(plane * 64) + bx)
              while _posted < _want:
                  _posted = fx.Int32(comm.load_i32_global_system_relaxed(
                      arg_scratch + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                      + fx.Int64(bx) * fx.Int64(4)))
              ktrace.range_pop()
              ktrace.range_push("S2 combine ring", fx.Int32(plane * 64) + bx)
              comm.fence_system_acquire()
              node_overflow = fx.Int32(0)
              if const_expr(RECV_STATUS):
                  node_overflow = _node_recv_overflow()
              # WRING: the chunk workers posted the ready values and rang; this
              # flush only returns a request covering the QP for Phase 2.
              for chunk in range(_wring.select(total_chunks, bx), total_chunks,
                                 fx.Int32(NUM_QP)):
                  _rail.put_value(
                      dev_comm, bx, fx.Int32(plane), group_ready_win,
                      _group_ready_off + fx.Int64(destination_peer_index * GROUP_PEER_BYTES)
                      + fx.Int64(chunk) * fx.Int64(8),
                      return_generation + fx.Int64(node_overflow), aggregate=True)
              _rail_req = fx.Int64(_rail.flush_async(
                  dev_comm, bx, fx.Int32(plane)))
              ktrace.mark("S2 ring", fx.Int32(plane * 64) + bx)
              if const_expr(part == 1 or NODES != 2):  # noqa: SIM102
                  if lane == fx.Int32(0):
                      comm.store_i64_global_relaxed(
                          arg_scratch + fx.Int64(S_REQ * 4 + peer_index * NUM_QP * 8)
                          + fx.Int64(bx) * fx.Int64(8), _rail_req)
              ktrace.range_pop()
        ktrace.range_pop()
        if const_expr(part != 1):
          # Phase 2: reap rail completion. The remote plane already rang the doorbell;
          # reap here after local-plane reduction.
          if const_expr(TRC):
           # Token-ready: this QP's owner posted and rang every batch of its QP
           # (_tr_owner_step drain at part 2's start); reap its last request.
           if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
               _nbq = _max_rt((total_chunks - bx + fx.Int32(NUM_QP - 1)) // fx.Int32(NUM_QP),
                              fx.Int32(0))
               _tb = arrival_ptr
               if _nbq > fx.Int32(0):
                   ktrace.range_push("wait:s2 combine cq", bx)
                   _rail.wait(dev_comm, bx, fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(
                       comm.load_i64_global_system_relaxed(
                           _tb + fx.Int64(TRL2["req"]) + fx.Int64(bx) * fx.Int64(8))).ir_value())))
                   ktrace.range_pop()
          else:
           if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
            for _peer_index in range_constexpr(NODES - 1):
                if const_expr(part == 2 or NODES != 2):
                    _rail_req = fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(
                        comm.load_i64_global(
                            arg_scratch + fx.Int64(S_REQ * 4 + _peer_index * NUM_QP * 8)
                            + fx.Int64(bx) * fx.Int64(8))).ir_value()))
                ktrace.range_push("wait:s2 combine cq", fx.Int32(_peer_index * 64) + bx)
                _rail.wait(dev_comm, bx, _rail_req)
                ktrace.range_pop()
                if lane == fx.Int32(0):
                    if const_expr(CNT_RLX):
                        comm.store_i32_global_system_relaxed(
                            arg_scratch + fx.Int64(S_WQE + _peer_index * NUM_QP) * fx.Int64(4)
                            + fx.Int64(bx) * fx.Int64(4), fx.Int32(0))
                    else:
                        comm.store_i32_system(
                            arg_scratch, fx.Int32(S_WQE + _peer_index * NUM_QP) + bx,
                            fx.Int32(0))
          # Phase 3: all CTAs perform inter-node reduction and unpermute output.
          # Both node partials are already reduced. Add and unpermute them;
          # synchronize once per CTA/chunk and distribute its work across waves.
          ktrace.range_push("S2 phase3")
          if const_expr(TRC):
              # A batch holds tokens of any local chunk: wait for all of them.
              ktrace.range_push("wait:s2 p3 local ready")
              for _c in range(tx, total_chunks, fx.Int32(THREADS)):
                  _wait_ready_relaxed(
                      ready_ptr
                      + fx.Int64(fx.Int32(local_plane * MAX_TOKENS) + _c * fx.Int32(CHUNK))
                      * fx.Int64(8), generation)
              ktrace.range_pop()
              _ridx_rx = (_s2_local(arena_ptr, "rail_idx", RIDX_OFF, RIDX_PLANE, _par)
                          + fx.Int64(MAX_TOKENS * 4))

          def _ck_poll(ck_first, ck):
              # CK_PAR: every chunk-start word loaded back to back, then
              # min(word - expected) (< 0 while any is behind).
              ws = [fx.Int64(comm.load_i64_global_system_relaxed(
                  ready_ptr + fx.Int64(fx.Int32(local_plane * MAX_TOKENS) + ck_first)
                  * fx.Int64(8)))]
              ex = [fx.Int64(generation)]
              for _pi in range_constexpr(NODES - 1):
                  ws.append(fx.Int64(comm.load_i64_global_system_relaxed(
                      group_ready_ptr + fx.Int64(_pi * GROUP_PEER_BYTES)
                      + fx.Int64(ck) * fx.Int64(8))))
                  ex.append(fx.Int64(return_generation))
              d = ws[0] - ex[0]
              for _i in range_constexpr(1, NODES):
                  di = ws[_i] - ex[_i]
                  d = (di < d).select(di, d)
              return d

          for ck in range(is_worker.select(wbx % total_chunks, total_chunks), total_chunks, wgrid):
            ck_first = ck * fx.Int32(CHUNK)
            ck_tok = _min_rt(fx.Int32(CHUNK), local_tokens - ck_first)
            ktrace.range_push("wait:s2 p3 ready", ck)
            if const_expr(CK_PAR and not TRC):
              if tx == fx.Int32(0):
                _ck_d = _ck_poll(ck_first, ck)
                while _ck_d < fx.Int64(0):
                    _ck_d = _ck_poll(ck_first, ck)
            if const_expr(not (CK_PAR and not TRC)):
             if tx == fx.Int32(0):
                # Phase 1 publishes readiness for the whole chunk together, so wait only on
                # its first token instead of performing 32 separate waits.
                if const_expr(not TRC):
                    _wait_ready_relaxed(
                        ready_ptr
                        + fx.Int64(fx.Int32(local_plane * MAX_TOKENS) + ck_first)
                        * fx.Int64(8), generation)
                    ktrace.mark("S2 p3 local", ck)
                for _peer_index in range_constexpr(NODES - 1):
                    _wait_ready_relaxed(
                        group_ready_ptr + fx.Int64(_peer_index * GROUP_PEER_BYTES)
                        + fx.Int64(ck) * fx.Int64(8), return_generation)
                    ktrace.mark("S2 p3 peer", fx.Int32(_peer_index * 64) + ck)
            gpu.barrier()
            _invalidate_l1()
            ktrace.range_pop()
            ktrace.range_push("S2 p3 reduce", ck)
            if const_expr(RECV_STATUS):  # noqa: SIM102
                # The first work CTA (chunk 0): with QPDED CTA0 is a QP owner
                # and never reaches this loop.
                if (wbx == fx.Int32(0)) & (tx == fx.Int32(0)):
                    overflow = _node_recv_overflow()
                    for _peer_index in range_constexpr(NODES - 1):
                        word = fx.Int64(comm.load_i64_global_system_relaxed(
                            group_ready_ptr + fx.Int64(_peer_index * GROUP_PEER_BYTES)
                            + fx.Int64(ck) * fx.Int64(8)))
                        overflow = overflow | fx.Int32(word & fx.Int64(1))
                    # The error bit is constant across this forward's chunks.
                    # CTA0 observes the local vote and every peer's first
                    # chunk, so one writer suffices for this rank's status.
                    if overflow != fx.Int32(0):
                        status_ptr = arena_ptr + fx.Int64(forward_status_off)
                        if const_expr(bool(buffer_regions)):
                            status_ptr = region_local_address(
                                arena_ptr, region_indices[1, "forward_status"], fx.Int64(0)
                            )
                        comm.store_i32_global_system_relaxed(status_ptr, fx.Int32(1))
            n_cta = (wgrid - ck + total_chunks - fx.Int32(1)) // total_chunks
            sub = wbx // total_chunks
            def _cmb_load(u):
                # Issue one unit's partial loads; decode/sum later in _cmb_sum.
                token = ck_first + u // fx.Int32(HPARTS)
                hpart = u - (u // fx.Int32(HPARTS)) * fx.Int32(HPARTS)
                col = (hpart * fx.Int32(64) + lane) * fx.Int32(VEC)
                rx_row = token
                if const_expr(TRC):
                    # rx row = batch position; its token came with the batch.
                    token = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(
                        comm.load_i32_global_system_relaxed(
                            _ridx_rx + fx.Int64(rx_row) * fx.Int64(4))).ir_value()))
                local_index = ((fx.Int32(local_plane * MAX_TOKENS) + token)
                               * fx.Int32(HIDDEN) + col)
                out_index = token * fx.Int32(HIDDEN) + col
                # FP8 mode decodes every node partial before summing; only
                # the remote partials crossed the rail.
                parts = []
                if const_expr(RAIL_FP8):
                    _lrow = ((fx.Int32(local_plane * MAX_TOKENS) + token)
                             * fx.Int32(ACC_ROW_BYTES))
                    parts.append((
                        buffer_ops.buffer_load(accum_rsrc, (_lrow + col) // fx.Int32(4),
                                               vec_width=2, dtype=T.i32),
                        buffer_ops.buffer_load(accum_rsrc,
                                               _lrow + fx.Int32(HIDDEN) + col // fx.Int32(32),
                                               vec_width=1, dtype=T.i8)))
                    for _peer_index in range_constexpr(NODES - 1):
                        _rrow = (fx.Int32(_peer_index * RX_PEER_BYTES)
                                 + rx_row * fx.Int32(ACC_ROW_BYTES))
                        parts.append((
                            buffer_ops.buffer_load(rx_rsrc, (_rrow + col) // fx.Int32(4),
                                                   vec_width=2, dtype=T.i32),
                            buffer_ops.buffer_load(rx_rsrc,
                                                   _rrow + fx.Int32(HIDDEN) + col // fx.Int32(32),
                                                   vec_width=1, dtype=T.i8)))
                else:
                    parts.append(buffer_ops.buffer_load(
                        accum_rsrc, local_index // fx.Int32(2), vec_width=4, dtype=T.i32))
                    for _peer_index in range_constexpr(NODES - 1):
                        parts.append(buffer_ops.buffer_load(
                            rx_rsrc,
                            fx.Int32(_peer_index * RX_PEER_BYTES // 4)
                            + out_index // fx.Int32(2), vec_width=4, dtype=T.i32))
                return out_index, parts

            def _cmb_store(ok, out_index, parts):
                totals = None
                for p in parts:
                    if const_expr(RAIL_FP8):
                        vals = _fp8_decode8(p[0], p[1])
                    else:
                        vals = fx.Vector(p).bitcast(BFloat16).to(Float32)
                    if const_expr(totals is None):
                        totals = [fx.Float32(vals[i]) for i in range_constexpr(VEC)]
                    else:
                        totals = [totals[i] + fx.Float32(vals[i]) for i in range_constexpr(VEC)]
                result = fx.Vector.from_elements(totals, Float32).to(BFloat16).bitcast(fx.Int32)
                buffer_ops.buffer_store(
                    result, out_rsrc, out_index // fx.Int32(2), mask=ok)

            # CMB_U units per wave per step: all their partial loads go out
            # before the first sum (one unit per step kept 2 loads in flight
            # and paid a vmcnt(0) per 1 KiB, t1024 ISA).
            _cstep = n_cta * fx.Int32(WAVES)
            _cend = ck_tok * fx.Int32(HPARTS)
            for u0 in range(sub * fx.Int32(WAVES) + wave, _cend, _cstep * fx.Int32(CMB_U)):
                _oks, _lds = [], []
                for _j in range_constexpr(CMB_U):
                    uj = u0 + fx.Int32(_j) * _cstep
                    okj = uj < _cend
                    _oks.append(okj)
                    _lds.append(_cmb_load(okj.select(uj, u0)))
                for _j in range_constexpr(CMB_U):
                    _cmb_store(_oks[_j], *_lds[_j])
            # Increment once per CTA/chunk. FINAL_DONE is local to this GPU, read by CTA0
            # at finalization, so agent scope suffices. System visibility is needed only
            # when sending peer credits, which already performs a release.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            if tx == fx.Int32(0):
                prev = fx.Int32((comm.atomic_add_agent if P3_RLX else comm.atomic_add_agent_acq_rel)(
                    arg_scratch + fx.Int64(S_P3 + ck) * fx.Int64(4),
                    fx.Int32(1)))
                if (prev + fx.Int32(1)) == n_cta:
                    if const_expr(P3_RLX and CNT_RLX):
                        comm.store_i32_global_system_relaxed(
                            arg_scratch + fx.Int64(S_P3) * fx.Int64(4) + fx.Int64(ck) * fx.Int64(4),
                            fx.Int32(0))
                    else:
                        comm.store_i32_system(
                            arg_scratch, fx.Int32(S_P3) + ck, fx.Int32(0))
                    _fin = fx.Int32((comm.atomic_add_system if P3_RLX else comm.atomic_add_system_acq_rel)(
                        arg_scratch + fx.Int64(S_FINAL) * fx.Int64(4),
                        ck_tok))
                    if const_expr(CRDEF):  # noqa: SIM102 (preserve staged DSL guards)
                        # No finalization with deferred credits: the last chunk
                        # resets the count for the next generation.
                        if (_fin + ck_tok) == local_tokens:
                            comm.atomic_add_agent(
                                arg_scratch + fx.Int64(S_FINAL) * fx.Int64(4),
                                fx.Int32(0) - local_tokens)
            ktrace.range_pop()
          fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
          gpu.barrier()
          ktrace.range_pop()
          # Finalization: exchange return_consumed credits.
          # remote_partial_rx has two parity slots, reused by generations N and N+2.
          # Without this handshake, nodes can drift by two generations and newer ready
          # values satisfy the old generation's >= wait, exposing a partially written
          # buffer without a hang. The handshake is therefore required for correctness.
          # CRDEF sends this generation's credits at the start of the next one.
          if const_expr(not CRDEF):  # noqa: SIM102 (preserve staged DSL guards)
           if bx == fx.Int32(0):
            ktrace.range_push("S2 credit")
            done_ptr = arg_scratch + fx.Int64(S_FINAL) * fx.Int64(4)
            if tx == fx.Int32(0):
                done = fx.Int32(_POLL32(done_ptr))
                ktrace.range_push("wait:s2 final done")
                while done < local_tokens:
                    done = fx.Int32(_POLL32(done_ptr))
                ktrace.range_pop()
                # Subtract the completed generation's count so the next starts from zero.
                comm.atomic_add_system_acq_rel(
                    done_ptr, fx.Int32(0) - local_tokens)
                # Without CRDEF this is SDMA (token_ready implies SDMA): every
                # node peer claimed its landing rows here before its data
                # (which we have read): free them for generation + 2, and
                # count this forward's two signals per peer.
                comm.store_i32_global_system_relaxed(
                    arrival_ptr + fx.Int64(SD_CTR_B), fx.Int32(0))
                comm.atomic_add_agent(
                    arg_scratch + fx.Int64(S_SDMA_EPOCH * 4), fx.Int32(1))
            gpu.barrier()
            if const_expr(CRPAR):
                # One wave per peer: each peer's ctx-0 QP has its own poster, so the
                # NODES-1 put/flush pairs go out in parallel instead of serially on wave 0.
                for _peer_index in range_constexpr(NODES - 1):
                    if wave == fx.Int32(_peer_index):
                        _peer_node = REMOTE_NODES[_peer_index]
                        _destination_index = node - int(node > _peer_node)
                        _rail.put_value(dev_comm, fx.Int32(0), fx.Int32(_peer_node),
                                        consumed_win, _consumed_off + fx.Int64(_destination_index * 8),
                                        generation, aggregate=True)
                        _cr_req = _rail.flush_async(dev_comm, fx.Int32(0), fx.Int32(_peer_node))
                        if const_expr(not CREDIT_ASYNC):  # noqa: SIM102 (preserve staged DSL guards)
                            ktrace.range_push("wait:s2 peer credit", fx.Int32(_peer_index))
                            if lane == fx.Int32(0):
                                _credit_ptr = credit_ptr + fx.Int64(_peer_index * 8)
                                _credit = fx.Int64(comm.load_i64_global_system(_credit_ptr))
                                while _credit < generation:
                                    _credit = fx.Int64(comm.load_i64_global_system(_credit_ptr))
                            ktrace.range_pop()
                        if const_expr(not CREDIT_NOWAIT):
                            ktrace.range_push("wait:s2 credit cq", fx.Int32(_peer_index))
                            _rail.wait(dev_comm, fx.Int32(0), _cr_req)
                            ktrace.range_pop()
            if const_expr(not CRPAR):  # noqa: SIM102 (preserve staged DSL guards)
              # More than 9 nodes: no token_ready, so credits never wait.
              if wave == fx.Int32(0):
                # The receive arrays use sorted peer indices, excluding self.
                for _peer_index in range_constexpr(NODES - 1):
                    _peer_node = REMOTE_NODES[_peer_index]
                    _destination_index = node - int(node > _peer_node)
                    _rail.put_value(dev_comm, fx.Int32(0), fx.Int32(_peer_node),
                                    consumed_win, _consumed_off + fx.Int64(_destination_index * 8),
                                    generation, aggregate=True)
                    _rail.flush_async(dev_comm, fx.Int32(0), fx.Int32(_peer_node))
            ktrace.range_pop()

    @flyc.jit
    def k2_remote_ready(dev_comm: fx.Int64, arena_ptr: fx.Int64, arg_scratch: fx.Int64, word_ptr):
        """Non-blocking form of part 1's opening wait: thread 0 stores 1 into the
        LDS word ``word_ptr`` when every node peer has published its remote-source
        half (and, with SDMA, the copy engine signalled it), else 0.  The caller
        broadcasts the word (barrier) so the whole CTA takes the same branch."""
        tx = fx.Int32(gpu.thread_id("x"))
        if tx == fx.Int32(0):
            epoch_ptr = arena_ptr + fx.Int64(epoch_off)
            if const_expr(bool(buffer_regions)):
                epoch_ptr = region_local_address(arena_ptr, region_indices[1, "epoch_gate"], fx.Int64(0))
            generation = fx.Int64(comm.load_i64_global_agent_relaxed(
                epoch_ptr))
            _par = generation & fx.Int64(1)
            arrival_ptr = _tr_words(arena_ptr, _par)
            ok = fx.Int32(1)
            for _p in range_constexpr(int(gpus_per_node)):
                w = fx.Int64(comm.load_i64_global_system_relaxed(
                    arrival_ptr + fx.Int64((int(gpus_per_node) + _p) * 8)))
                ok = (w < generation).select(fx.Int32(0), ok)
            if const_expr(sdma):
                _epoch = fx.Int32(comm.load_i32_global_system_relaxed(
                    arg_scratch + fx.Int64(S_SDMA_EPOCH * 4)))
                _sd = cco.DevComm(
                    region_local_dev_comm(arena_ptr, len(buffer_regions))
                    if buffer_regions else dev_comm).sdma()
                _want = fx.Int64(_epoch) * fx.Int64(2) + fx.Int64(1)
                for _p in range_constexpr(int(gpus_per_node)):
                    if const_expr(_p != LOCAL_RANK):
                        w = fx.Int64(comm.load_i64_global_system_relaxed(
                            fx.Int64(_sd.signal_slot(fx.Int32(_p), fx.Int32(0)))))
                        ok = (w < _want).select(fx.Int32(0), ok)
            fx.ptr_store(ok, word_ptr)

    @flyc.jit
    def k2_tr_init(arena_ptr: fx.Int64, local_tokens: fx.Int32, bx: fx.Int32, grid: fx.Int32):
        """Every CTA, before kernel1: clear the other parity's token-ready words
        (stream order: its last forward is over and the next one cannot start
        before ours ends), then add -E to this parity's counters (E = rows of
        the token its node peers will compute), publishing the tokens it closes."""
        tx = fx.Int32(gpu.thread_id("x"))
        gen, par = _tr_gen(arena_ptr)
        cur = _tr_words(arena_ptr, par)
        oth = _tr_words(arena_ptr, fx.Int64(1) - par)
        step = grid * fx.Int32(THREADS)
        for t in range(bx * fx.Int32(THREADS) + tx, fx.Int32(MAX_TOKENS), step):
            comm.store_i32_global_system_relaxed(
                oth + fx.Int64(TRL2["cnt"]) + fx.Int64(t) * fx.Int64(4), fx.Int32(0))
        if bx == fx.Int32(0):
            for w in range(tx, fx.Int32(MAX_TOKENS // 4 + 1), fx.Int32(THREADS)):
                comm.store_i32_global_system_relaxed(
                    oth + fx.Int64(TRL2["bdone"]) + fx.Int64(w) * fx.Int64(4), fx.Int32(0))
                comm.store_i32_global_system_relaxed(
                    oth + fx.Int64(TRL2["issued"]) + fx.Int64(w) * fx.Int64(4), fx.Int32(0))
            if tx == fx.Int32(0):
                comm.store_i32_global_system_relaxed(oth + fx.Int64(TRL2["head"]), fx.Int32(0))
        mask_base = _s2_local(arena_ptr, "node_dest_slot_mask", slot_mask_off, parity_planes[1], par)
        for t in range(bx * fx.Int32(THREADS) + tx, local_tokens, step):
            m = fx.Int32(comm.load_i32_global_system_relaxed(
                mask_base + fx.Int64(fx.Int32(remote_plane * MAX_TOKENS) + t) * fx.Int64(4)))
            e = fx.Int32(0)
            for _k in range_constexpr(TOPK):
                e = e + ((m >> fx.Int32(_k)) & fx.Int32(1))
            old = fx.Int32(comm.atomic_add_system(
                cur + fx.Int64(TRL2["cnt"]) + fx.Int64(t) * fx.Int64(4), fx.Int32(0) - e))
            if old == e:
                comm.store_i64_global_system_relaxed(
                    cur + fx.Int64(TRL2["q"]) + fx.Int64(t) * fx.Int64(8), gen)

    @flyc.jit
    def _tr_landed_wave(arena_ptr, par, cur, g32, pos, lane):
        # One token per wave, one slot per lane. A single probe never holds
        # a GEMM2 ticket waiting for a copy-engine chunk to complete.
        qe = fx.Int64(0)
        if lane == fx.Int32(0):
            qe = fx.Int64(comm.load_i64_global_system_relaxed(
                cur + fx.Int64(TRL2["q"]) + fx.Int64(pos) * fx.Int64(8)))
        qe = fx.Int64(rocdl.readfirstlane(T.i64, qe.ir_value()))
        good = qe == g32  # full generation, token-indexed compute-ready word
        tok = pos
        if good:
            ti = fx.Int32(remote_plane * MAX_TOKENS) + tok
            sm = fx.Int32(0)
            if lane == fx.Int32(0):
                sm = fx.Int32(comm.load_i32_global_system_relaxed(
                    _s2_local(arena_ptr, "node_dest_slot_mask", slot_mask_off, parity_planes[1], par)
                    + fx.Int64(ti) * fx.Int64(4)))
            sm = fx.Int32(rocdl.readfirstlane(T.i32, sm.ir_value()))
            if lane < fx.Int32(TOPK):  # noqa: SIM102
                if ((sm >> lane) & fx.Int32(1)) != fx.Int32(0):
                    inv = fx.Int32(comm.load_i32_global_system_relaxed(
                        cur + fx.Int64(SD_INV_B)
                        + fx.Int64(ti * fx.Int32(TOPK) + lane) * fx.Int64(4)))
                    if inv < fx.Int32(0):
                        src = inv.shrui(fx.Int32(28)) & fx.Int32(7)
                        prog = fx.Int64(comm.load_i64_global_system_relaxed(
                            cur + fx.Int64(TRL2["prog"]) + fx.Int64(src) * fx.Int64(8)))
                        good = ((prog.shrui(fx.Int64(32)) == (g32 & fx.Int64(0xFFFFFFFF)))
                            & ((prog & fx.Int64(0xFFFFFFFF))
                               > fx.Int64(inv & fx.Int32(0x0FFFFFFF))))
        missing = fx.Int64(rocdl.ballot(T.i64, (~good).ir_value()))
        return (missing == fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))

    @flyc.jit
    def _tr_reduce(arena_ptr, par, cur, pos, lane, tok):
        """One wave: reduce token tok's (landed, see _tr_landed_wave)
        remote-plane rows (all HPARTS, RED_U at a time) into accumulator row
        pos, record the token id for the batch."""
        tix = fx.Int32(remote_plane * MAX_TOKENS) + tok
        sm = fx.Int32(0)
        if lane == fx.Int32(0):
            sm = fx.Int32(comm.load_i32_global_system_relaxed(
                _s2_local(arena_ptr, "node_dest_slot_mask", slot_mask_off, parity_planes[1], par)
                + fx.Int64(tix) * fx.Int64(4)))
        sm = fx.Int32(rocdl.readfirstlane(T.i32, sm.ir_value()))
        # Landing map is immutable once this token has passed readiness.
        # Fetch each valid row once rather than for every hidden-part group.
        tr_rows = []
        for slot in range_constexpr(TOPK):
            row = fx.Int32(0)
            if lane == fx.Int32(0):  # noqa: SIM102
                if ((sm >> fx.Int32(slot)) & fx.Int32(1)) != fx.Int32(0):
                    rec = fx.Int32(comm.load_i32_global_system_relaxed(
                        cur + fx.Int64(SD_INV_B)
                        + fx.Int64(tix * fx.Int32(TOPK) + fx.Int32(slot)) * fx.Int64(4)))
                    row = (rec & fx.Int32(0x0FFFFFFF)) * fx.Int32(SD_RB8)
            tr_rows.append(fx.Int32(rocdl.readfirstlane(T.i32, row.ir_value())))
        inbox_rs = buffer_ops.create_buffer_resource_from_addr(
            _s2_local(arena_ptr, "plane_slot_inbox", inbox_off, parity_planes[0], par),
            num_records_bytes=fx.Int32(inbox_bytes))
        acc_rs = buffer_ops.create_buffer_resource_from_addr(
            _s2_local(arena_ptr, "node_accumulator", accumulator_off, parity_planes[2], par),
            num_records_bytes=fx.Int32(accumulator_bytes))
        arow = (fx.Int32(remote_plane * MAX_TOKENS) + pos) * fx.Int32(ACC_ROW_BYTES)
        for _hg in range_constexpr(0, HPARTS, RED_U):
            hps = list(range(_hg, min(_hg + RED_U, HPARTS)))
            cols = [(fx.Int32(_hp * 64) + lane) * fx.Int32(VEC) for _hp in hps]
            tots = [fx.Vector.filled(VEC, 0.0, Float32) for _hp in hps]
            for _rb in range_constexpr(RED_BATCHES):
                vals, scales = [], []
                for _i in range_constexpr(len(hps)):
                    _vi = []
                    for _rj in range_constexpr(RED_BATCH):
                        slot = _rb * RED_BATCH + _rj
                        if const_expr(slot < TOPK):
                            ok = ((sm >> fx.Int32(slot)) & fx.Int32(1)) != fx.Int32(0)
                            row = tr_rows[slot]
                            _vi.append(buffer_ops.buffer_load(inbox_rs,
                                (row + cols[_i]) // fx.Int32(4), vec_width=2,
                                dtype=T.i32, mask=ok, cache_modifier=17))
                            scales.append(buffer_ops.buffer_load(inbox_rs,
                                row + fx.Int32(HIDDEN) + cols[_i] // fx.Int32(32),
                                vec_width=1, dtype=T.i8, mask=ok, cache_modifier=17))
                    vals.append(_vi)
                for _i in range_constexpr(len(hps)):
                    for _k in range_constexpr(len(vals[_i])):
                        sc = scales[_i * len(vals[_i]) + _k]
                        tots[_i] = tots[_i] + _fp8_decode8(vals[_i][_k],
                            sc)
                if const_expr(_rb + 1 < RED_BATCHES):
                    rocdl.sched_barrier(0)
            for _i in range_constexpr(len(hps)):
                _vals = [fx.Float32(tots[_i][k]) for k in range_constexpr(VEC)]
                _w, _e8m0, _is_ldr = _fp8_encode8(_vals, lane, VEC=VEC)
                buffer_ops.buffer_store(
                    fx.Vector.from_elements(_w, fx.Int32), acc_rs, (arow + cols[_i]) // fx.Int32(4))
                buffer_ops.buffer_store(
                    _e8m0.to(fx.Int8), acc_rs, arow + fx.Int32(HIDDEN) + cols[_i] // fx.Int32(32),
                    mask=_is_ldr)
        if lane == fx.Int32(0):
            comm.store_i32_global_system_relaxed(
                _s2_local(arena_ptr, "rail_idx", RIDX_OFF, RIDX_PLANE, par)
                + fx.Int64(pos) * fx.Int64(4), tok)

    @flyc.jit
    def _tr_post(dev_comm, arena_win, arena_ptr, par, gen, b, local_tokens):
        """Wave 0 of QP b % NUM_QP's owner CTA (see _tr_owner_step): batch b's
        rows, ids, then its ready word; the owner rings after it."""
        comm.fence_system_release()
        qp = b % fx.Int32(NUM_QP)
        pos0 = b * fx.Int32(CHUNK)
        nt = _min_rt(fx.Int32(CHUNK), local_tokens - pos0)
        rb = fx.Int64(RECORD_BYTES)
        rx_w, rx_o = _s2_window(arena_win, arena_ptr, "remote_partial_rx", rx_off,
                                parity_planes[3], par)
        acc_w, acc_o = _s2_window(arena_win, arena_ptr, "node_accumulator", accumulator_off,
                                  parity_planes[2], par)
        _rail.put(dev_comm, qp, fx.Int32(remote_node), rx_w,
                  rx_o + fx.Int64(pos0) * rb,
                  acc_w,
                  acc_o + fx.Int64(remote_plane * MAX_TOKENS) * rb + fx.Int64(pos0) * rb,
                  fx.Int64(nt) * rb, aggregate=True)
        ridx_w, ridx = _s2_window(arena_win, arena_ptr, "rail_idx", RIDX_OFF, RIDX_PLANE, par)
        _rail.put(dev_comm, qp, fx.Int32(remote_node), ridx_w,
                  ridx + fx.Int64(MAX_TOKENS * 4) + fx.Int64(pos0) * fx.Int64(4),
                  ridx_w, ridx + fx.Int64(pos0) * fx.Int64(4),
                  fx.Int64(nt) * fx.Int64(4), aggregate=True)
        gr_w, gr_o = _s2_window(arena_win, arena_ptr, "return_group_ready", group_ready_off,
                                parity_planes[5], par)
        _rail.put_value(dev_comm, qp, fx.Int32(remote_node), gr_w,
                        gr_o + fx.Int64(b) * fx.Int64(8), gen, aggregate=True)
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)

    @flyc.jit
    def _tr_owner_step(dev_comm, arena_win, arena_ptr, par, gen, cur, local_tokens, qp, lane,
                       drain=False):
        # Only wave 0 of CTA qp touches this QP. Reducers publish bdone after
        # their drained output stores; this owner posts and rings serially.
        # No post/flush overlap and no posted/rung handoff are required.
        nb = _ceil_div_rt(local_tokens, fx.Int32(CHUNK))
        if const_expr(((MAX_TOKENS + CHUNK - 1) // CHUNK) <= NUM_QP):
            if qp < nb:
                issued = fx.Int32(0)
                if lane == fx.Int32(0):
                    issued = fx.Int32(comm.load_i32_global_system_relaxed(
                        cur + fx.Int64(TRL2["issued"]) + fx.Int64(qp) * fx.Int64(4)))
                issued = fx.Int32(rocdl.readfirstlane(T.i32, issued.ir_value()))
                if issued == fx.Int32(0):
                    done = fx.Int32(0)
                    if lane == fx.Int32(0):
                        done = fx.Int32(comm.load_i32_global_system_relaxed(
                            cur + fx.Int64(TRL2["bdone"]) + fx.Int64(qp) * fx.Int64(4)))
                    done = fx.Int32(rocdl.readfirstlane(T.i32, done.ir_value()))
                    want = _min_rt(fx.Int32(CHUNK), local_tokens - qp * fx.Int32(CHUNK))
                    if const_expr(drain):
                        ktrace.range_push("wait:s2 tr bdone", qp)
                        while done < want:
                            fx.rocdl.s_sleep(1)
                            if lane == fx.Int32(0):
                                done = fx.Int32(comm.load_i32_global_system_relaxed(
                                    cur + fx.Int64(TRL2["bdone"]) + fx.Int64(qp) * fx.Int64(4)))
                            done = fx.Int32(rocdl.readfirstlane(T.i32, done.ir_value()))
                        ktrace.range_pop()
                    if done == want:
                        comm.fence_system_acquire()
                        ktrace.mark("S2 tr post", qp)
                        _tr_post(dev_comm, arena_win, arena_ptr, par, gen, qp, local_tokens)
                        rq = fx.Int64(_rail.flush_async(dev_comm, qp, fx.Int32(remote_node)))
                        if lane == fx.Int32(0):
                            comm.store_i64_global_system_relaxed(
                                cur + fx.Int64(TRL2["req"]) + fx.Int64(qp) * fx.Int64(8), rq)
                            comm.store_i32_global_system_relaxed(
                                cur + fx.Int64(TRL2["issued"]) + fx.Int64(qp) * fx.Int64(4),
                                fx.Int32(1))
        else:
            more = fx.Int32(1)
            while more != fx.Int32(0):
                more = fx.Int32(0)
                for b in range(qp, nb, fx.Int32(NUM_QP)):
                    issued = fx.Int32(0)
                    if lane == fx.Int32(0):
                        issued = fx.Int32(comm.load_i32_global_system_relaxed(
                            cur + fx.Int64(TRL2["issued"]) + fx.Int64(b) * fx.Int64(4)))
                    issued = fx.Int32(rocdl.readfirstlane(T.i32, issued.ir_value()))
                    if issued == fx.Int32(0):
                        done = fx.Int32(0)
                        if lane == fx.Int32(0):
                            done = fx.Int32(comm.load_i32_global_system_relaxed(
                                cur + fx.Int64(TRL2["bdone"]) + fx.Int64(b) * fx.Int64(4)))
                        done = fx.Int32(rocdl.readfirstlane(T.i32, done.ir_value()))
                        want = _min_rt(fx.Int32(CHUNK), local_tokens - b * fx.Int32(CHUNK))
                        if done == want:
                            comm.fence_system_acquire()
                            ktrace.mark("S2 tr post", b)
                            _tr_post(dev_comm, arena_win, arena_ptr, par, gen, b, local_tokens)
                            rq = fx.Int64(_rail.flush_async(dev_comm, qp, fx.Int32(remote_node)))
                            if lane == fx.Int32(0):
                                comm.store_i64_global_system_relaxed(
                                    cur + fx.Int64(TRL2["req"]) + fx.Int64(qp) * fx.Int64(8), rq)
                                comm.store_i32_global_system_relaxed(
                                    cur + fx.Int64(TRL2["issued"]) + fx.Int64(b) * fx.Int64(4),
                                    fx.Int32(1))
                        else:
                            more = fx.Int32(1)
                if const_expr(drain):
                    if more != fx.Int32(0):
                        fx.rocdl.s_sleep(1)
                else:
                    more = fx.Int32(0)

    @flyc.jit
    def _tr_work(arena_ptr, lw, par, cur, p0, n, tx, wave, lane, tok):
        # Waves that landed a token (lw(4 + wave) = its offset in the packed
        # range, else -1) reduce it; thread 0 then counts the packed range
        # into its batches' bdone words for the QP owners (_tr_owner_step).
        offset = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(4 + wave)).ir_value()))
        if offset >= fx.Int32(0):
            ktrace.range_push("S2 tr reduce", tok)
            _tr_reduce(arena_ptr, par, cur, p0 + offset, lane, tok)
            ktrace.range_pop()
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        gpu.barrier()
        if tx == fx.Int32(0):  # noqa: SIM102
            if n > fx.Int32(0):
                b0 = p0 // fx.Int32(CHUNK)
                b1 = (p0 + n - fx.Int32(1)) // fx.Int32(CHUNK)
                c0 = _min_rt(n, (b0 + fx.Int32(1)) * fx.Int32(CHUNK) - p0)
                comm.atomic_add_agent_acq_rel(
                    cur + fx.Int64(TRL2["bdone"]) + fx.Int64(b0) * fx.Int64(4), c0)
                if b1 != b0:
                    comm.atomic_add_agent_acq_rel(
                        cur + fx.Int64(TRL2["bdone"]) + fx.Int64(b1) * fx.Int64(4), n - c0)

    @flyc.jit
    def k2_tr_sdma_step(dev_comm, arena_win, arena_ptr, local_tokens, bx, lw, drain,
                        pre=None, post=None, owner_grid=256):
        # Fixed CTA/wave ownership replaces the global queue, scan and CAS.
        # Each service round probes one token per wave without waiting while
        # a CTA holds a GEMM ticket. The cursor covers all assigned tokens.
        tx = fx.Int32(gpu.thread_id("x"))
        wave, lane = tx // fx.Int32(64), tx % fx.Int32(64)
        gen, par = _tr_gen(arena_ptr)
        cur = _tr_words(arena_ptr, par)
        rounds = _ceil_div(MAX_TOKENS, owner_grid * WAVES)
        words = _ceil_div(rounds, 32)
        cursor_word = 12 + words * WAVES
        done_word = cursor_word + 1
        # Once all fixed-owner tokens have been reduced, GEMM2 may still
        # have tickets. Preserve producer publication and QP progress, but
        # stop probing completed tokens and packing empty service rounds.
        stride = fx.Int32(owner_grid * WAVES)
        want = (local_tokens // stride) * fx.Int32(WAVES) + _max_rt(
            _min_rt(local_tokens % stride - bx * fx.Int32(WAVES), fx.Int32(WAVES)),
            fx.Int32(0))
        done_before = fx.Int32(rocdl.readfirstlane(T.i32,
            fx.ptr_load(lw(done_word)).ir_value()))
        service = done_before < want
        if tx == fx.Int32(0):
            if const_expr(pre is not None):
                pre()
            if service:
                cursor = fx.Int32(fx.ptr_load(lw(cursor_word)))
                fx.ptr_store(cursor, lw(0))
                fx.ptr_store((cursor + fx.Int32(1)) % fx.Int32(rounds), lw(cursor_word))
        if const_expr(pre is not None):  # noqa: SIM114
            gpu.barrier()
        elif service:
            gpu.barrier()
        if const_expr(post is not None):
            post()
        n = fx.Int32(0)
        if service:
            cursor = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(0)).ir_value()))
            tok = bx * fx.Int32(WAVES) + wave + cursor * fx.Int32(owner_grid * WAVES)
            bit = fx.Int32(1) << (cursor % fx.Int32(32))
            bitmap_ptr = lw(12 + (cursor // fx.Int32(32)) * fx.Int32(WAVES) + wave)
            got = fx.Int32(0)
            if tok < local_tokens:
                bitmap = fx.Int32(0)
                if lane == fx.Int32(0):
                    bitmap = fx.Int32(fx.ptr_load(bitmap_ptr))
                bitmap = fx.Int32(rocdl.readfirstlane(T.i32, bitmap.ir_value()))
                if (bitmap & bit) == fx.Int32(0):
                    got = fx.Int32(_tr_landed_wave(arena_ptr, par, cur, gen, tok, lane))
                    if lane == fx.Int32(0):  # noqa: SIM102
                        if got != fx.Int32(0):
                            fx.ptr_store(bitmap | bit, bitmap_ptr)
            if lane == fx.Int32(0):
                fx.ptr_store(got, lw(4 + wave))
            gpu.barrier()
            if tx == fx.Int32(0):
                n = fx.Int32(0)
                for w in range_constexpr(WAVES):
                    have = fx.Int32(fx.ptr_load(lw(4 + w)))
                    fx.ptr_store((have != fx.Int32(0)).select(n, fx.Int32(-1)), lw(4 + w))
                    n = n + have
                packed = fx.Int32(0)
                if n != fx.Int32(0):
                    packed = fx.Int32(comm.atomic_add_agent(cur + fx.Int64(TRL2["head"]), n))
                fx.ptr_store(packed, lw(0))
                fx.ptr_store(n, lw(1))
                done = fx.Int32(fx.ptr_load(lw(done_word)))
                fx.ptr_store(done + n, lw(done_word))
            gpu.barrier()
            packed = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(0)).ir_value()))
            n = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(1)).ir_value()))
            if n != fx.Int32(0):
                _tr_work(arena_ptr, lw, par, cur, packed, n, tx, wave, lane, tok)
        if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
            _tr_owner_step(dev_comm, arena_win, arena_ptr, par, gen, cur, local_tokens, bx, lane)
        if const_expr(drain):
            if n == fx.Int32(0):
                fx.rocdl.s_sleep(16)
            if tx == fx.Int32(0):
                done = fx.Int32(fx.ptr_load(lw(done_word)))
                # lw3 remains stable until all waves cross the next barrier.
                fx.ptr_store((done < want).select(fx.Int32(1), fx.Int32(0)), lw(3))
            gpu.barrier()
            return fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(3)).ir_value()))
        return n

    return SimpleNamespace(
        kernel_name=kernel_name, body=k2_body, remote_ready=k2_remote_ready,
        tr_init=k2_tr_init, tr_step=k2_tr_sdma_step,
        token_ready=TRC, threads=THREADS)


# ---------------------------------------------------------------------------
# Standalone fused Stage2 helper: kernel1 and kernel2 in one launch after
# a separate Stage1 launch. The operator uses single_kernel.py instead.
#
# Every CTA runs the kernel1 body (GEMM2 + node push + the once-per-kernel
# arrival publish); CTAs below ``k2_ctas`` then run the kernel2 body with their
# own block index.  No role claim and no grid barrier: kernel2 only waits on
# the arrival flags, and kernel1 never waits on kernel2.  The grid is the
# resident CTA count (see ``resident_ctas`` in compile_mega_moe_stage2), so
# every kernel2 CTA is resident; consecutive indices spread it over the CUs.
# ---------------------------------------------------------------------------


def compile_stage2_fused(k1_kw: dict, k2_kw: dict, k2_ctas: int):
    from .stage2_pipeline import compile_stage2_pipeline

    pipeline = compile_stage2_pipeline(k1_kw, k2_kw, k2_ctas)
    k1, k2 = pipeline.k1, pipeline.k2
    grid_ctas = pipeline.grid
    kernel_name = "megamoe_s2f_" + k1.kernel_name[len("megamoe_"):] + "__" + k2.kernel_name[len("megamoe_"):]
    if pipeline.k2_ctas != grid_ctas:
        kernel_name += f"_k2c{pipeline.k2_ctas}"
    threads = pipeline.threads
    # One 8-wave CTA per CU: two waves per SIMD.
    wpe = 2

    # fmt: off
    @flyc.kernel(name=kernel_name, known_block_size=[threads, 1, 1])
    def fused(arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
        arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
        arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
        i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
        i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
        dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
        arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
        arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
        arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64, arg_tr_sdprog: fx.Int64):
    # fmt: on
        pipeline.body(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum,
                      arg_stids, arg_sweights, arg_trb, arg_p2p_comb_inp, i32_max_m_blocks,
                      i32_inter, i32_hidden, arg_arrival_count, i64_generation, arg_a_tile_map,
                      i32_local_rank, dev_comm, arena_win, arena_ptr, arg_output_bf16,
                      arg_scratch, local_tokens, arg_expert_count, arg_sd_send, arg_sd_tb,
                      arg_sd_plan, arg_sd_cdone, arg_tr_mcnt, arg_tr_sdprog)

    # fmt: off
    @flyc.jit
    def launch(arg_aq: fx.Int64, arg_ascale: fx.Int64, arg_bq: fx.Int64, arg_bscale: fx.Int64,
        arg_eids: fx.Int64, arg_cumsum: fx.Int64, arg_stids: fx.Int64, arg_sweights: fx.Int64,
        arg_trb: fx.Int64, arg_p2p_comb_inp: fx.Int64, i32_max_m_blocks: fx.Int32,
        i32_inter: fx.Int32, i32_hidden: fx.Int32, arg_arrival_count: fx.Int64,
        i64_generation: fx.Int64, arg_a_tile_map: fx.Int64, i32_local_rank: fx.Int32,
        dev_comm: fx.Int64, arena_win: fx.Int64, arena_ptr: fx.Int64,
        arg_output_bf16: fx.Int64, arg_scratch: fx.Int64, local_tokens: fx.Int32,
        arg_expert_count: fx.Int64, arg_sd_send: fx.Int64, arg_sd_tb: fx.Int64,
        arg_sd_plan: fx.Int64, arg_sd_cdone: fx.Int64, arg_tr_mcnt: fx.Int64, arg_tr_sdprog: fx.Int64, stream: fx.Stream):
    # fmt: on
        fused(arg_aq, arg_ascale, arg_bq, arg_bscale, arg_eids, arg_cumsum, arg_stids,
              arg_sweights, arg_trb, arg_p2p_comb_inp, i32_max_m_blocks, i32_inter,
              i32_hidden, arg_arrival_count, i64_generation, arg_a_tile_map, i32_local_rank,
              dev_comm, arena_win, arena_ptr, arg_output_bf16, arg_scratch, local_tokens,
              arg_expert_count, arg_sd_send, arg_sd_tb, arg_sd_plan, arg_sd_cdone, arg_tr_mcnt, arg_tr_sdprog,
              value_attrs={"rocdl.waves_per_eu": wpe,
                           "rocdl.flat_work_group_size": f"{threads},{threads}"},
              ).launch(grid=(grid_ctas, 1, 1), block=(threads, 1, 1), stream=stream)

    launch.kernel_name = kernel_name
    return launch
