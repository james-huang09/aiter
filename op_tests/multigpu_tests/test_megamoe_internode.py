# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""EP16 inter-node MegaMoE test: accuracy and performance in one pass.

Run the same command on both nodes (2 nodes x 8 GPUs), only --node-rank differs::

    python3 op_tests/multigpu_tests/test_megamoe_internode.py \\
        --node-rank 0 --master-addr <node0 ip> --master-port 29500 --tag k3_dsv4 \\
        --network kimi_k3,dsv4 --tpr-list 16384,4096,512,128,32 --fixtures random,eplb

Run with plain ``python3`` it is the launcher: it sets the transport
environment, then starts one torchrun job per network in --network, in order,
each on --master-port + its index.  Output is printed and also written to
<out-dir>/<tag>/node<r>.log; the exit code goes to node<r>.status.  With several
networks each one keeps its results in <out-dir>/<tag>/<network>/results.json
(one network: <out-dir>/<tag>/results.json).

Inside torchrun (RANK set) it is one network's worker.  Every (TPR, fixture)
case runs in that process, largest TPR first:

  check      fused eager output vs MORI dispatch/combine with the same weights
             and activation quantization (A4: fused_moe; A8: PyTorch expert
             arithmetic), then CUDA-graph replays vs eager, with changed
             inputs and swapped routing in between (--no-check skips all)
  total      GPU events around the full graph replay, including quantization
             and communication; global minimum across all ranks and mean of
             each rank's mean, both over the last 20 timed replays.
             With --iters 40, both estimators use replays 21-40.
             Also report the per-replay maximum across ranks at p50/p90.
             Mega and SmallOp use the same warmup and sampling procedure
  breakdown  fused only: torch.profiler over --prof-replays more replays;
             per-kernel rows from the last --prof-tail of them.  The small-op
             graph is not profiled: under torch.profiler its replay now and then
             deadlocks inside HIP (a roctracer completion callback against the
             launching thread), which hangs all 16 ranks

--timing picks total and/or breakdown; --paths picks the fused operator and/or
the small-op baseline (quant + MORI dispatch + tuned fused_moe + MORI combine).

  --network kimi_k3 --tpr-list 128,256,512,1024 --fixtures eplb,random
  --network dsv4 --tpr-list 512 --paths smallop --timing total
  --network kimi_k3 --tpr-list 128,512 --fixtures permuted --timing none
  --network dsv41_flash --tpr-list 128 --fixtures hot-rank0,zipf-1.0,zipf-1.2

Every fixture reports received routes per rank and max/mean load. Zipf draws
distinct experts per token; hot-rank0 biases rank0's experts by 6.0. The
rank-mixed-skew generator keeps rank selection balanced and concentrates
expert load on the first half of the ranks, providing a different control.

--redundant R (EPLB redundant experts, fused path only): the operator gets
experts + EP*R physical experts, rank r owning [r*(L+R), (r+1)*(L+R)) with
L = experts/EP; replica weights are copies of their logical expert's. The
routing is drawn over the logical experts and mapped to physical ids
(Placement: ring = node-local replicas for eplb/random/hot-rank0; hot0 /
hot0_eplb for the hot-rank0-rep / hot-rank0-eplb fixtures), one copy per
(token, slot) by --replica-select. The reference runs MORI + the logical
experts' weights on phy2log of the physical ids; every check also sends the
same logical routing to all four replica policies ([REPLICA] lines)::

  --network m4 --redundant 8 --tpr-list 128 --fixtures eplb,random,hot-rank0,hot-rank0-rep

--fused-shared-experts N (fused path only): the operator also gets N_MAX=max(N, 2)
shared experts (random MXFP4 weights, the same on every rank) and every forward
passes fused_shared_experts=N with random per-row shared weights. The reference
adds an FP32 torch term per shared expert (dequantized MX x, W1, activation,
requantization as the kernel does, W2, times the weight, rounded to BF16) to the
MORI routed reference. The eager check also sends the same call as LOCAL_REPLICA
input (topk+N columns, epr+N experts per rank) and requires a bitwise match.
--shared-baseline picks what is timed instead of the fused kernel, each checked
against the same reference::

  fmoe     forward(N=0) + per-rank MXFP8 quant + aiter fused_moe over the N shared
           experts (topk=N, INTERLEAVE w1) + add: what a caller does without fusion
  replica  a second operator with topk+N and epr+N experts per rank, fed
           LOCAL_REPLICA ids (the shared experts dispatched as local routes)

  --network m4 --fused-quant a8w4 --paths fused --tpr-list 128 --fixtures eplb \\
      --fused-shared-experts 2 [--shared-baseline fmoe|replica]
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = (
    "eplb",
    "random",
    "permuted",
    "file",
    "hot-rank0",
    "rank-mixed-skew",
    "zipf-1.0",
    "zipf-1.2",
    # --redundant only, hot-rank0 routing: rank 0's experts replicated on every
    # other rank (Placement "hot0"), or the EPLB-rebalanced layout ("hot0_eplb").
    "hot-rank0-rep",
    "hot-rank0-eplb",
)
# --replica-select policies (logical expert -> one of its physical copies).
REPLICA_POLICIES = ("rr", "random", "primary", "redundant")
# Same logical routing, two replica choices: outputs within this relL2 (v2's
# _REPLICA_RTOL) unless the node-partial FP8 rounding regroups (replica_check).
REPLICA_RTOL = 1e-2

NETWORKS = {
    "kimi_k3": {
        "model_dim": 3584,
        "inter_dim": 3072,
        "experts": 896,
        "topk": 16,
        "activation": "situv2",
        "swiglu_limit": 0.0,
        "smallop_quant": "a4w4",
        "fmoe_csv": "aiter/configs/model_configs/kimik3_a4w4_tuned_fmoe.csv",
    },
    "dsv4": {
        "model_dim": 7168,
        "inter_dim": 3072,
        "experts": 384,
        "topk": 6,
        "activation": "silu",
        "swiglu_limit": 10.0,
        "smallop_quant": "a8w4",
        "fmoe_csv": "aiter/configs/model_configs/dsv4_fp8fp4_tuned_fmoe.csv",
    },
    # DeepSeek-V4.1-Flash (config.json: hidden 5120, moe_intermediate 2304, 384 routed
    # experts, top-6, SwiGLU limit 10).  The fused_moe tables carry no EP16 row
    # (24 experts/rank): run the small-op baseline with --allow-tune-miss.
    "dsv41_flash": {
        "model_dim": 5120,
        "inter_dim": 2304,
        "experts": 384,
        "topk": 6,
        "activation": "silu",
        "swiglu_limit": 10.0,
        "smallop_quant": "a4w4",
        "fmoe_csv": "aiter/configs/model_configs/dsv41_fp4_tuned_fmoe.csv",
    },
    # MiniMax-M4 (hidden 7168, inter 5120, 384 routed experts, top-4), aligned with
    # MegaMoEV2's M4 layout: SwiGLU-OAI (AITER ActivationType.Swiglu) clamped at 7.
    # The node partials cross the rail in FP8 (comm_quant "fp8", 1x32 E8M0): at
    # TPR 1024 the BF16 return is ~300 us at rail line rate, the kernel's tail.  No
    # fused_moe table carries its shape (the DSv4 a8w4 table stands in): run the
    # small-op baseline with --allow-tune-miss.
    "m4": {
        "model_dim": 7168,
        "inter_dim": 5120,
        "experts": 384,
        "topk": 4,
        "activation": "swigluoai",
        "swiglu_limit": 7.0,
        "smallop_quant": "a8w4",
        "comm_quant": "fp8",
        "fused_quant": "a8w4",
        "fmoe_csv": "aiter/configs/model_configs/dsv4_fp8fp4_tuned_fmoe.csv",
    },
}
# torchrun owns the physical EP size; ordinary Python retains the EP16 default.
EP_SIZE = int(os.environ.get("WORLD_SIZE", "16"))
GPUS_PER_NODE = 8

# Per-shape knobs come from the paired tune table (mega_moe_internode_tuned.csv,
# else the built-in rule).  A sweep passes --set <key>=<its own table>; the
# guard resolves the same table, so it stays on for those.
TILE_ENV_KEYS = ("AITER_CONFIG_MEGAMOE_INTERNODE",)

SMALLOP_ENV = {
    "a4w4": {"AITER_SITUV2_A4W4": "1", "AITER_SITUV2_A8W4": "0"},
    # Otherwise Silu+interleave picks a bf16 activation for small M.
    "a8w4": {
        "AITER_BF16_FP8_MOE_BOUND": "0",
        "AITER_SITUV2_A4W4": "0",
        "AITER_SITUV2_A8W4": "1",
        "ATOM_MOE_GU_ITLV": "1",
    },
}

# MORI launch geometry of the two small-op paths (dispatch blocks, RDMA blocks).
MORI_BLOCKS = {"a4w4": (96, 64), "a8w4": (256, 128)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--network",
        default="kimi_k3",
        help=f"comma separated, run in order; one of {sorted(NETWORKS)}",
    )
    p.add_argument("--model-dim", type=int)
    p.add_argument("--inter-dim", type=int)
    p.add_argument("--experts", type=int)
    p.add_argument(
        "--redundant",
        type=int,
        default=0,
        help="EPLB redundant experts per rank R: the operator gets experts + world*R "
        "physical experts (logical experts per rank + R a rank, rank r owns "
        "[r*(L+R), (r+1)*(L+R))); replicas are weight copies; the reference "
        "computes the logical experts",
    )
    p.add_argument(
        "--replica-select",
        choices=REPLICA_POLICIES,
        default="random",
        help="--redundant: physical copy per (token, slot) of the timed routing: random "
        "(uniform, as vLLM's EPLB map; default), rr = (token + slot) %% copies, primary "
        "(home slot), redundant (last copy). On the structured eplb fixture rr sends every "
        "token of a (rank, expert) to the same copy (one active copy per expert)",
    )
    p.add_argument("--topk", type=int)
    p.add_argument("--activation", "--act", choices=("silu", "situv2", "swigluoai"))
    p.add_argument("--situ-beta", type=float, default=1.0)
    p.add_argument("--situ-linear-beta", type=float, default=1.0)
    p.add_argument("--tpr-list", default="512", help="tokens per rank, comma separated")
    p.add_argument(
        "--fixtures",
        default="eplb,random",
        help=f"route fixtures, comma separated: {', '.join(FIXTURES)}",
    )
    p.add_argument(
        "--input-rows",
        type=int,
        default=0,
        help="tokens per rank per call when below the TPR (operator built for the TPR, "
        "e.g. --tpr-list 128 --input-rows 96); 0: the full TPR",
    )
    p.add_argument(
        "--route-file",
        default="",
        help="file fixture: DIR:KEY:CHUNK (routes dumped from a serving run)",
    )
    p.add_argument(
        "--paths", default="fused,smallop", help="fused and/or smallop, comma separated"
    )
    p.add_argument(
        "--timing",
        default="total,breakdown",
        help="total and/or breakdown, comma separated; none = accuracy only",
    )
    p.add_argument("--check", dest="check", action="store_true", default=True)
    p.add_argument(
        "--no-check",
        dest="check",
        action="store_false",
        help="skip the eager reference and the replay checks",
    )
    p.add_argument("--rel-l2-threshold", type=float, default=5e-2)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument(
        "--prof-replays",
        type=int,
        default=20,
        help="replays recorded by torch.profiler for the breakdown",
    )
    p.add_argument(
        "--prof-tail",
        type=int,
        default=5,
        help="last profiled replays used for the breakdown statistics",
    )
    p.add_argument(
        "--comm-quant",
        choices=("fp8", "none"),
        default=None,
        help="node-partial format: fp8 quantizes both local and remote partials; none keeps "
        "BF16 (default: the network's, else fp8)",
    )
    p.add_argument("--smallop-quant", choices=("a4w4", "a8w4"))
    p.add_argument(
        "--mori-kernel",
        choices=("v1_ll", "v2_ll"),
        default="v1_ll",
        help="MORI dispatch/combine for the reference and small-op; v2_ll requires a8w4",
    )
    p.add_argument("--mori-num-qp", type=int, default=8)
    p.add_argument(
        "--fused-quant",
        choices=("a4w4", "a8w4"),
        default=None,
        help="fused path quant (default: the network's, else a4w4)",
    )
    p.add_argument(
        "--max-recv-routes-per-rank",
        type=int,
        help="explicit fused receive-route capacity; overflow aborts the GPU launch",
    )
    p.add_argument(
        "--fused-shared-experts",
        type=int,
        default=0,
        help="N shared experts fused into the operator (forward(fused_shared_experts=N)); "
        "0 = routed only",
    )
    p.add_argument(
        "--shared-baseline",
        choices=("none", "fmoe", "replica"),
        default="none",
        help="with --fused-shared-experts: time N=0 + fused_moe shared experts (fmoe) or "
        "a topk+N LOCAL_REPLICA operator (replica) instead of the fused kernel",
    )
    p.add_argument("--fmoe-csv", help="fused_moe tune table for the small-op baseline")
    p.add_argument(
        "--allow-tune-miss",
        action="store_true",
        help="do not fail when the small-op fused_moe misses its tune table",
    )
    p.add_argument(
        "--set",
        dest="env_set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="env override (repeatable); anything but a tile tune table "
        "disables the kernel-name guard",
    )
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out-dir", default="trace_data/internode")
    p.add_argument("--tag", default="run")
    p.add_argument(
        "--max-idle-gpu-use",
        type=int,
        choices=range(4),
        default=0,
        help="allowed idle utilization counter (0-3%%), for measured VF residual counters",
    )
    p.add_argument(
        "--max-idle-vram-gib",
        type=float,
        default=2.0,
        help="preflight: VRAM an idle GPU may already hold",
    )
    g = p.add_argument_group("launcher (plain python3 entry)")
    g.add_argument("--nnodes", type=int, choices=(2, 4), default=2)
    g.add_argument("--node-rank", type=int)
    g.add_argument("--master-addr", help="node0 address")
    g.add_argument(
        "--master-port",
        type=int,
        default=29500,
        help="network i of --network uses this + i",
    )
    g.add_argument("--timeout", type=int, default=3600, help="seconds per network")
    g.add_argument(
        "--socket-ifname",
        default="enp193s0f1np1",
        help="Gloo / MORI bootstrap interface",
    )
    g.add_argument(
        "--torchrun-wrap",
        default="",
        help="torchrun --no-python wrapper (e.g. rocprofv3 --att on one rank); "
        "the test script and its args follow it",
    )
    args = p.parse_args(argv)
    if args.node_rank is not None and not 0 <= args.node_rank < args.nnodes:
        p.error("--node-rank must be within --nnodes")
    args.networks = list(dict.fromkeys(v for v in args.network.split(",") if v))
    if not args.networks or set(args.networks) - set(NETWORKS):
        p.error(
            f"--network takes a comma separated subset of {sorted(NETWORKS)}, "
            f"got {args.network!r}"
        )
    if "RANK" in os.environ and len(args.networks) != 1:
        p.error("a torchrun worker runs one network")
    args.network = args.networks[0]
    if args.comm_quant is None:
        args.comm_quant = NETWORKS[args.network].get("comm_quant", "fp8")
    if args.fused_quant is None:
        args.fused_quant = NETWORKS[args.network].get("fused_quant", "a4w4")
    args.paths = split_choices(p, "--paths", args.paths, ("fused", "smallop"))
    args.timing = split_choices(
        p, "--timing", args.timing, ("total", "breakdown", "none")
    )
    args.timing.discard("none")
    fixtures = split_choices(p, "--fixtures", args.fixtures, FIXTURES)
    if args.redundant < 0:
        p.error("--redundant must be >= 0")
    if args.redundant:
        if "smallop" in args.paths:
            p.error("--redundant runs the fused path only (--paths fused)")
        if fixtures & {"permuted", "file"}:
            p.error("--redundant takes logical routings: no permuted/file fixture")
    elif fixtures & {"hot-rank0-rep", "hot-rank0-eplb"}:
        p.error("the hot-rank0-rep/-eplb fixtures need --redundant")
    if args.fused_shared_experts < 0:
        p.error("--fused-shared-experts must be >= 0")
    if args.fused_shared_experts:
        if args.redundant or args.paths != {"fused"}:
            p.error("--fused-shared-experts runs the fused path only, without --redundant")
    elif args.shared_baseline != "none":
        p.error("--shared-baseline needs --fused-shared-experts")
    # The CCO symmetric memory is pooled and only grows, so the largest window
    # goes first: TPR descending, eplb last within a TPR.
    args.fixtures = sorted(fixtures, key=lambda f: (f == "eplb", f))
    args.tprs = sorted({int(v) for v in args.tpr_list.split(",") if v}, reverse=True)
    if not args.tprs:
        p.error("--tpr-list is empty")
    if not 1 <= args.prof_tail <= args.prof_replays or args.iters < 1:
        p.error("need iters >= 1 and 1 <= prof-tail <= prof-replays")
    if args.mori_num_qp < 1:
        p.error("--mori-num-qp must be positive")
    if args.mori_kernel == "v2_ll":
        for network in args.networks:
            smallop_quant = args.smallop_quant or NETWORKS[network]["smallop_quant"]
            if (
                args.check and "fused" in args.paths and args.fused_quant != "a8w4"
            ) or ("smallop" in args.paths and smallop_quant != "a8w4"):
                p.error(
                    "--mori-kernel v2_ll requires a8w4 for the reference and small-op"
                )
    return args


def split_choices(parser, flag, value, allowed):
    items = {v for v in value.split(",") if v}
    if not items or items - set(allowed):
        parser.error(
            f"{flag} takes a comma separated subset of {allowed}, got {value!r}"
        )
    return items


def resolve_network(args):
    net = dict(NETWORKS[args.network])
    for key in ("model_dim", "inter_dim", "experts", "topk", "activation"):
        if getattr(args, key) is not None:
            net[key] = getattr(args, key)
    if args.smallop_quant:
        net["smallop_quant"] = args.smallop_quant
        if args.network == "dsv41_flash" and args.smallop_quant == "a8w4":
            net["fmoe_csv"] = "aiter/configs/model_configs/dsv41_fp8fp4_tuned_fmoe.csv"
        elif args.network == "kimi_k3" and args.smallop_quant == "a8w4":
            net["fmoe_csv"] = "aiter/configs/model_configs/kimik3_a8w4_tuned_fmoe.csv"
    if args.fmoe_csv:
        net["fmoe_csv"] = args.fmoe_csv
    # --redundant: "experts" is the operator's physical count from here on.
    net["logical_experts"] = net["experts"]
    if args.redundant:
        if net["experts"] % EP_SIZE or args.redundant > net["experts"] // EP_SIZE:
            raise ValueError(
                "--redundant needs experts % EP == 0 and R <= logical experts per rank"
            )
        net["experts"] += EP_SIZE * args.redundant
    return net


def apply_env(args, net):
    """Must run before any aiter import: some flags are read at import."""
    # A table path left in the caller's shell would silently replace the tuned
    # tables; sweeps pass theirs through --set.
    for key in TILE_ENV_KEYS:
        os.environ.pop(key, None)
    for item in args.env_set:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        os.environ[key] = value
    csv = Path(net["fmoe_csv"])
    os.environ["AITER_CONFIG_FMOE"] = str(csv if csv.is_absolute() else REPO_ROOT / csv)
    os.environ.update(SMALLOP_ENV[net["smallop_quant"]])
    os.environ.setdefault("AITER_LOG_LEVEL", "INFO")


def fixture_route(fixture, topk):
    """Map a fixture name to the input route pattern and the route cap per rank."""
    if fixture == "eplb":
        return ("cross_node" if topk == EP_SIZE else "eplb-balanced"), 1
    if fixture == "permuted":
        if topk != 16:
            raise ValueError("the permuted fixture tables are defined for topk=16 only")
        return "permuted-arbitrary-topk", 4
    if fixture == "file":
        return "file", topk
    if fixture in ("hot-rank0", "rank-mixed-skew", "zipf-1.0", "zipf-1.2"):
        return fixture, topk
    if fixture in ("hot-rank0-rep", "hot-rank0-eplb"):
        return "hot-rank0", topk
    return "rank-balanced-hot", topk


# --------------------------------------------------------------------------
# --redundant: physical expert placement and replica selection
# --------------------------------------------------------------------------


class Placement:
    """Physical layout of EPLB redundant experts (what ATOM's EPLB hands the operator).

    L logical experts, R redundant slots per rank, P = L + world*R physical experts.
    Rank r owns physical [r*(L/world + R), (r+1)*(L/world + R)) -- the operator's
    contiguous ``owner = id // LOCAL_EXPERTS``.  Slot s < L/world of rank r holds its
    home logical expert r*L/world + s (the primary copy); slots L/world.. hold replicas:

    ring  replicas of the first R logical experts of the next rank in the same node
          (local rank lr+1 mod gpus_per_node): every replicated expert has 2 copies,
          all on one node, as DeepSeek's hierarchical EPLB keeps replicas inside the
          node (a token's per-node slot set never changes, so the rail traffic and the
          node-partial grouping of the combine do not depend on the replica choice).
          Each rank gives R home experts half its load and takes R halves back, so a
          balanced logical routing stays balanced.
    hot0  ranks 1.. hold rank 0's L/world experts round robin (R slots each: with
          R=8 and 24 experts a rank every one of them has 1 + 15*8/24 = 6 copies);
          rank 0's own R slots are ring replicas.  For the hot-rank0 routing: the
          hot experts are copied away, rank 0 keeps its home copies (1/6 of the load).
    hot0_eplb  what an EPLB rebalance of the hot-rank0 load produces (no home
          slots): rank 0's L/world hot experts get c copies each, h = c*L/world/world
          on every rank (largest c that divides evenly and leaves room for the cold
          experts; M4 EP16 R=8: c=6, h=9), the cold experts fill the other slots
          round robin over the ranks, spare slots duplicate the next rank's cold experts.

    ``phy2log[p]`` is the logical expert of physical p; ``log2phy[l, :copies[l]]``
    its physical copies, primary (the home slot, else the lowest id) first.
    """

    KINDS = ("ring", "hot0", "hot0_eplb")

    def __init__(self, kind, logical, world, redundant, gpus_per_node, device):
        import torch

        if kind not in self.KINDS:
            raise ValueError(f"unknown placement {kind!r}")
        lpr = logical // world
        if logical % world or not 0 < redundant <= lpr:
            raise ValueError("placement needs logical % world == 0 and 0 < R <= L/world")
        self.kind, self.logical, self.world = kind, logical, world
        self.lpr, self.redundant, self.ppr = lpr, redundant, lpr + redundant
        self.physical = world * self.ppr
        self.gpus_per_node = gpus_per_node
        if kind == "hot0_eplb":
            phy2log = self._hot_eplb()
        else:
            phy2log = []
            for r in range(world):
                node, local = divmod(r, gpus_per_node)
                if kind == "hot0" and r > 0:
                    extra = [((r - 1) * redundant + s) % lpr for s in range(redundant)]
                else:
                    q = node * gpus_per_node + (local + 1) % gpus_per_node
                    extra = [q * lpr + s for s in range(redundant)]
                phy2log += list(range(r * lpr, (r + 1) * lpr)) + extra
        copies = [[] for _ in range(logical)]
        for p, l in enumerate(phy2log):
            copies[l].append(p)
        for l, c in enumerate(copies):
            if not c:
                raise AssertionError(f"logical expert {l} has no physical copy")
            home = (l // lpr) * self.ppr + l % lpr
            first = home if home in c else c[0]
            c.remove(first)
            copies[l] = [first] + c
        width = max(len(c) for c in copies)
        self.phy2log_list = phy2log
        self.phy2log = torch.tensor(phy2log, dtype=torch.int64, device=device)
        self.copies = torch.tensor([len(c) for c in copies], dtype=torch.int64, device=device)
        self.log2phy = torch.tensor(
            [c + [-1] * (width - len(c)) for c in copies], dtype=torch.int64, device=device
        )

    def _hot_eplb(self):
        lpr, ppr, world = self.lpr, self.ppr, self.world
        cold = list(range(lpr, self.logical))
        cold_min = -(-len(cold) // world)
        c = next(
            (
                c
                for c in range(world, 0, -1)
                if lpr * c % world == 0 and lpr * c // world <= ppr - cold_min
            ),
            None,
        )
        if c is None:
            raise ValueError("hot0_eplb: no even hot-copy count fits")
        h = lpr * c // world
        self.hot_copies = c
        cold_of = [cold[r::world] for r in range(world)]
        phy2log = []
        for r in range(world):
            hot = [(h * r + i) % lpr for i in range(h)]
            mine = list(cold_of[r])
            spare = (x for x in cold_of[(r + 1) % world] if x not in mine)
            while len(hot) + len(mine) < ppr:
                mine.append(next(spare))
            phy2log += hot + mine
        return phy2log

    def rank_logical(self, rank):
        """Logical expert of each of the rank's physical weight slots."""
        return self.phy2log_list[rank * self.ppr : (rank + 1) * self.ppr]

    def to_logical(self, ids):
        import torch

        logical = self.phy2log[ids.clamp_min(0).long()]
        return torch.where(ids >= 0, logical, ids.long()).to(ids.dtype)

    def to_physical(self, ids, policy, *, seed=0):
        """Logical top-k ids [tokens, topk] -> physical ids; -1 stays -1."""
        import torch

        valid = ids >= 0
        logical = ids.clamp_min(0).long()
        count = self.copies[logical]
        if policy == "primary":
            pick = torch.zeros_like(count)
        elif policy == "redundant":
            pick = count - 1
        elif policy == "rr":
            token = torch.arange(ids.shape[0], device=ids.device)[:, None]
            slot = torch.arange(ids.shape[1], device=ids.device)[None, :]
            pick = (token + slot) % count
        elif policy == "random":
            gen = torch.Generator(device=ids.device).manual_seed(seed)
            draw = torch.randint(
                0, 1 << 30, ids.shape, generator=gen, device=ids.device
            )
            pick = draw % count
        else:
            raise ValueError(f"unknown replica policy {policy!r}")
        physical = self.log2phy[logical, pick]
        return torch.where(valid, physical, ids.long()).to(ids.dtype)

    def describe(self):
        counts = self.copies.cpu().tolist()
        hist = {}
        for c in counts:
            hist[c] = hist.get(c, 0) + 1
        return {
            "kind": self.kind,
            "logical": self.logical,
            "physical": self.physical,
            "redundant_per_rank": self.redundant,
            "experts_per_rank": self.ppr,
            "copies_histogram": {str(k): v for k, v in sorted(hist.items())},
            **({"hot_copies": self.hot_copies} if self.kind == "hot0_eplb" else {}),
        }


class LogicalView:
    """The reference's view of a physical case: logical expert ids (phy2log of the
    candidate's current physical ids, so checks that rewrite them stay paired),
    the rank's home logical experts' weights and mask; the rest is shared."""

    def __init__(self, shared, placement, weights, mask):
        self._shared, self._placement = shared, placement
        self.prepared_weights, self.local_expert_mask = weights, mask

    def __getattr__(self, name):
        return getattr(self._shared, name)

    @property
    def topk_ids(self):
        return self._placement.to_logical(self._shared.topk_ids)


# --------------------------------------------------------------------------
# Input shapes and tensors
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Shape:
    tokens: int
    hidden: int
    inter: int
    experts: int
    topk: int
    ep_size: int = 16
    gpus_per_node: int = 8
    activation: str = "silu"

    def validate(self) -> None:
        if (
            self.gpus_per_node <= 0
            or self.ep_size % self.gpus_per_node
            or self.ep_size // self.gpus_per_node < 2
        ):
            raise ValueError("EP size must divide into at least two logical nodes")
        if self.experts <= 0 or self.experts % self.ep_size:
            raise ValueError("experts must be a positive multiple of the EP size")
        if not 1 <= self.topk <= 16:
            raise ValueError("topk must be in [1, 16] for the rank-slot ABI")
        if self.activation not in ("silu", "situv2", "swigluoai"):
            raise ValueError("activation must be silu, situv2 or swigluoai")

    @property
    def local_experts(self) -> int:
        return self.experts // self.ep_size


@dataclass
class Weights:
    """Packed FP4 expert weights and E8M0 scales in the operator's layouts."""

    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    # The a8w4 small-op baseline's w1: the same values, gate/up interleaved in
    # the A16W4 preshuffle. Its w2 is the operator's A16W4 w2 as is.
    w1_gate_up: torch.Tensor | None = None
    w1_gate_up_scale: torch.Tensor | None = None


@dataclass
class SharedInputs:
    x: torch.Tensor
    a_quant: torch.Tensor
    a_scale: torch.Tensor
    route_weights: torch.Tensor
    topk_ids: torch.Tensor
    prepared_weights: Weights
    local_expert_mask: torch.Tensor
    input_rows: int | None = None
    route_metadata: dict | None = None
    # --redundant: the logical routing topk_ids was mapped from, and the placement.
    logical_ids: torch.Tensor | None = None
    placement: Placement | None = None


# --------------------------------------------------------------------------
# Process setup
# --------------------------------------------------------------------------


def _idle_failures(cards, max_idle_vram, max_idle_gpu_use=0):
    """Zero utilization alone does not exclude an idle inference server."""
    devices = {k: v for k, v in cards.items() if k.startswith("card")}
    failures = (
        [] if len(devices) == 8 else [f"expected 8 GPUs, observed {len(devices)}"]
    )
    for name, value in devices.items():
        try:
            used = int(value["VRAM Total Used Memory (B)"])
            busy = int(value["GPU use (%)"])
        except (KeyError, TypeError, ValueError):
            failures.append(f"{name}: incomplete utilization/VRAM evidence")
            continue
        if used > max_idle_vram or busy > max_idle_gpu_use:
            failures.append(f"{name}: VRAM={used} bytes, GPU use={busy}%")
    return failures


def _guard_idle_gpus(output_dir, max_idle_vram, max_idle_gpu_use=0):
    """All physical nodes must be idle before any rank allocates; Gloo only.

    Local rank 0 of each node samples rocm-smi up to three times (startup
    activity gets two seconds to settle); ``max_idle_vram`` (bytes) is the VRAM
    an idle card may hold.
    """
    import torch.distributed as dist

    local = None
    if int(os.environ["LOCAL_RANK"]) == 0:
        observations = []
        for attempt in range(3):
            observed = {"cards": {}, "failures": []}
            try:
                result = subprocess.run(
                    ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--json"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=20,
                )
                observed["cards"] = json.loads(result.stdout)
                observed["failures"] = _idle_failures(
                    observed["cards"], max_idle_vram, max_idle_gpu_use
                )
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                observed["failures"] = [str(error)]
            observations.append(observed)
            if not observed["failures"]:
                break
            if attempt < 2:
                time.sleep(1)
        local = {
            "rank": dist.get_rank(),
            **observations[-1],
            "observations": observations,
        }
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local)
    nodes = [row for row in gathered if row is not None]
    expected_nodes = dist.get_world_size() // int(os.environ["LOCAL_WORLD_SIZE"])
    failed = len(nodes) != expected_nodes or any(row["failures"] for row in nodes)
    if local is not None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "occupancy_preflight.json").write_text(
            json.dumps({"passed": not failed, "nodes": nodes}, indent=2) + "\n"
        )
    if failed:
        raise RuntimeError(
            "EP test window is occupied or unverified; no GPU job "
            f"started. See occupancy_preflight.json: "
            f"{[(r['rank'], r['failures'][:2]) for r in nodes]}"
        )


def setup_dist(
    preflight_dir, max_idle_vram=2 << 30, *, use_shmem=True, max_idle_gpu_use=0
):
    """Gloo for coordination; bootstrap MORI SHMEM when small-op needs it.

    MORI owns the GPU/IB transport, so no NCCL/RCCL fabric is created: it may
    pick different RoCE rails/GID indices.
    """
    import torch
    import torch.distributed as dist

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group("gloo")
    try:
        _guard_idle_gpus(preflight_dir, max_idle_vram, max_idle_gpu_use)
    except Exception:
        dist.destroy_process_group()
        raise
    torch.cuda.set_device(local_rank)
    if use_shmem:
        import mori.shmem as ms
        import torch._C._distributed_c10d as c10d

        c10d._register_process_group("default", dist.group.WORLD)
        ms.shmem_torch_process_group_init("default")
    return rank, world, torch.device("cuda", local_rank)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

# permuted-arbitrary-topk (topk 16): local and remote routes with non-adjacent
# slots per rank and repeated exact expert IDs. On four logical nodes, successive
# tokens rotate the remote choice through all three other nodes.
_ARBITRARY_REMOTE = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1)
_ARBITRARY_RANK_DELTA = (0, 3, 2, 3, 0, 5, 2, 5, 0, 3, 6, 7, 0, 5, 6, 7)
_ARBITRARY_EXPERT_VARIANT = (0, 1, 2, 1, 3, 4, 2, 4, 0, 5, 6, 7, 3, 4, 6, 7)


def _permuted_arbitrary_topk(shape, rank):
    import torch

    token = torch.arange(shape.tokens, dtype=torch.int64).view(-1, 1)
    slot = torch.arange(shape.topk, dtype=torch.int64).view(1, -1)
    node, local_rank = divmod(rank, shape.gpus_per_node)
    nodes = shape.ep_size // shape.gpus_per_node
    remote = torch.tensor(_ARBITRARY_REMOTE, dtype=torch.int64).view(1, -1)
    delta = torch.tensor(_ARBITRARY_RANK_DELTA, dtype=torch.int64).view(1, -1)
    remote_node = (node + 1 + token % (nodes - 1)) % nodes
    owner_node = torch.where(remote != 0, remote_node, torch.full_like(remote, node))
    owner = (
        owner_node * shape.gpus_per_node + (local_rank + delta) % shape.gpus_per_node
    ).expand(shape.tokens, -1)
    variant = torch.tensor(_ARBITRARY_EXPERT_VARIANT, dtype=torch.int64).view(1, -1)
    base = (token * 7 + rank * 3) % shape.local_experts
    topk_ids = owner * shape.local_experts + (base + variant) % shape.local_experts
    # Distinct weights per slot, depending on source rank and token.
    numerators = ((token * 17 + slot * 29 + rank * 11) % 251 + 1).to(torch.float32)
    return topk_ids.to(torch.int32), numerators / numerators.sum(dim=1, keepdim=True)


def _balanced_routes(shape, rank, generator, device, *, per_node_group):
    """Balanced routes across ranks, with one route per rank when topk is EP.

    per_node_group=False is TestWideEpMoe's cross_node (topk == ep_size);
    True rotates the expert per group of gpus_per_node tokens so every local
    expert gets equal load for topk < ep_size too (eplb-balanced).
    """
    import torch

    token = rank * shape.tokens + torch.arange(shape.tokens, device=device)
    slot = torch.arange(shape.topk, device=device)
    nodes = shape.ep_size // shape.gpus_per_node
    if nodes == 2:
        # Preserve the EP16 2x8 fixture exactly for baseline comparisons.
        owner = (slot % 2)[None, :] * shape.gpus_per_node + (
            token[:, None] + slot // 2
        ) % shape.gpus_per_node
        group = (
            token[:, None] // shape.gpus_per_node if per_node_group else token[:, None]
        )
        expert = (group * (shape.topk // 2) + slot // 2) % shape.local_experts
    else:
        # Each block of EP tokens contributes one route for every slot to every
        # rank. The expert index cycles in the same order on all ranks.
        owner = (token[:, None] + slot[None, :]) % shape.ep_size
        expert = (
            (token[:, None] // shape.ep_size) * shape.topk + slot[None, :]
        ) % shape.local_experts
    topk_ids = (owner * shape.local_experts + expert).to(torch.int32)
    route_weights = torch.rand(
        (shape.tokens, shape.topk), generator=generator, device=device
    ).softmax(dim=-1)
    return topk_ids, route_weights


ROUTE_PATTERNS = (
    "rank-balanced-hot",
    "cross_node",
    "eplb-balanced",
    "permuted-arbitrary-topk",
    "file",
    "hot-rank0",
    "rank-mixed-skew",
    "zipf-1.0",
    "zipf-1.2",
)

# "file": replay routes dumped from a serving run.  Set by the test driver:
# (directory, key such as "s3_l45", chunk index); each rank reads
# <dir>/<key>_rank<r>.pt and takes rows [chunk*tokens, (chunk+1)*tokens).
ROUTE_FILE = None
# --input-rows: tokens each rank feeds per call (< the operator's max_tok_per_rank,
# e.g. TPR 96 on an mtpr-128 operator); None = the full TPR.
INPUT_ROWS = None


def _balanced_perm(d, key, experts, ep_size):
    """EPLB-r0-like placement: logical expert -> physical id, greedy by load."""
    import torch

    load = torch.zeros(experts, dtype=torch.long)
    for r in range(ep_size):
        ids = torch.load(f"{d}/{key}_rank{r}.pt")["ids"].long().flatten()
        load += torch.bincount(ids[ids >= 0], minlength=experts)
    epr = experts // ep_size
    rank_load = [0] * ep_size
    slots = [0] * ep_size
    phys = torch.empty(experts, dtype=torch.int32)
    for e in torch.argsort(load, descending=True).tolist():
        r = min(
            (r for r in range(ep_size) if slots[r] < epr), key=lambda r: rank_load[r]
        )
        phys[e] = r * epr + slots[r]
        slots[r] += 1
        rank_load[r] += int(load[e])
    return phys


def _file_routes(shape, rank, device):
    import torch

    d, key, chunk = ROUTE_FILE[:3]
    if chunk < 0:
        raise ValueError("route-file chunk must be nonnegative")
    path = Path(d) / f"{key}_rank{rank}.pt"
    blob = torch.load(path, map_location="cpu", weights_only=True)
    ids, wts = blob["ids"].to(torch.int32), blob["wts"].to(torch.float32)
    if ids.ndim != 2 or ids.shape != wts.shape or ids.shape[1] != shape.topk:
        raise ValueError(f"{path}: incompatible top-k shape")
    if (
        not torch.isfinite(wts).all()
        or not ((ids == -1) | ((ids >= 0) & (ids < shape.experts))).all()
    ):
        raise ValueError(f"{path}: invalid expert IDs or nonfinite weights")
    meta = blob.get("metadata", {})
    if meta and (meta["rank"] != rank or meta["rows"] != len(ids)):
        raise ValueError(f"{path}: metadata does not match rank/rows")
    if len(ROUTE_FILE) > 3 and ROUTE_FILE[3]:
        phys = _balanced_perm(d, ROUTE_FILE[3], shape.experts, shape.ep_size)
        ids = torch.where(ids >= 0, phys[ids.clamp_min(0).long()], ids)
    rows = ids[chunk * shape.tokens : (chunk + 1) * shape.tokens]
    w = wts[chunk * shape.tokens : (chunk + 1) * shape.tokens]
    # Preserve inactive routes. A valid expert with zero weight still performs
    # communication and GEMM work, so it cannot stand in for a padding slot.
    out_ids = torch.full((shape.tokens, shape.topk), -1, dtype=torch.int32)
    out_w = torch.zeros(shape.tokens, shape.topk)
    n = rows.shape[0]
    valid = rows >= 0
    out_ids[:n] = rows
    out_w[:n] = torch.where(valid, w, 0.0)
    route_meta = {
        "rank": rank,
        "file": str(path),
        "layer": meta.get("layer"),
        "chunk": chunk,
        "source_rows": len(ids),
        "input_rows": n,
        "capacity": shape.tokens,
        "valid_slots": int(valid.sum()),
        "tokens_across_dp": meta.get("tokens_across_dp"),
        "destination_routes": torch.bincount(
            rows[valid].long() // shape.local_experts, minlength=shape.ep_size
        ).tolist(),
        "expert_routes": torch.bincount(
            rows[valid].long(), minlength=shape.experts
        ).tolist(),
    }
    return out_ids.to(device).contiguous(), out_w.to(device).contiguous(), route_meta


def shared_inputs(shape, rank, device, *, route_pattern, seed, prepared_weights):
    """Activations and routes of one case; the weights are passed in."""
    import torch

    # rank-balanced-hot is bench_mega_moe_v2.py's own generator.
    from aiter.ops.quant import per_1x32_f4_quant
    from op_tests.multigpu_tests.bench_mega_moe_v2 import make_inputs

    if route_pattern not in ROUTE_PATTERNS:
        raise ValueError(f"unsupported route pattern {route_pattern!r}")
    x, route_weights, topk_ids = make_inputs(
        shape.tokens,
        rank,
        shape.ep_size,
        shape.hidden,
        shape.experts,
        shape.topk,
        (
            route_pattern
            if route_pattern in ("hot-rank0", "rank-mixed-skew")
            else "rank-balanced-hot"
        ),
        6.0 if route_pattern == "hot-rank0" else 0.6,
        device,
    )
    route_meta = None
    balanced = route_pattern in ("cross_node", "eplb-balanced")
    if seed != 1234 or balanced:
        generator = torch.Generator(device=device).manual_seed(seed + rank)
        x.normal_(generator=generator)
    if balanced:
        if route_pattern == "cross_node" and shape.topk != shape.ep_size:
            raise ValueError("cross_node needs topk == ep_size; use eplb-balanced")
        if shape.ep_size // shape.gpus_per_node == 2 and (
            shape.topk % 2 or shape.topk // 2 > shape.gpus_per_node
        ):
            raise ValueError("eplb routing needs even topk <= 2 * gpus_per_node")
        topk_ids, route_weights = _balanced_routes(
            shape,
            rank,
            generator,
            device,
            per_node_group=route_pattern == "eplb-balanced",
        )
    elif route_pattern == "file":
        topk_ids, route_weights, route_meta = _file_routes(shape, rank, device)
    elif route_pattern == "permuted-arbitrary-topk":
        if shape.topk != 16:
            raise ValueError("the permuted fixture is defined for topk=16 only")
        ids, weights = _permuted_arbitrary_topk(shape, rank)
        topk_ids, route_weights = ids.to(device), weights.to(device)
    elif route_pattern.startswith("zipf-"):
        generator = torch.Generator(device=device).manual_seed(seed + rank)
        alpha = float(route_pattern.removeprefix("zipf-"))
        probabilities = torch.arange(
            1, shape.experts + 1, dtype=torch.float32, device=device
        ).pow(-alpha)
        topk_ids = torch.multinomial(
            probabilities.expand(shape.tokens, -1),
            shape.topk,
            replacement=False,
            generator=generator,
        ).to(torch.int32)
        route_weights = torch.rand(
            (shape.tokens, shape.topk), generator=generator, device=device
        ).softmax(dim=-1)
    a_quant, a_scale = per_1x32_f4_quant(x, shuffle=False)
    local_mask = torch.zeros(shape.experts, dtype=torch.int32, device=device)
    local_mask[rank * shape.local_experts : (rank + 1) * shape.local_experts] = 1
    return SharedInputs(
        x,
        a_quant,
        a_scale,
        route_weights,
        topk_ids,
        prepared_weights,
        local_mask,
        input_rows=(
            route_meta["input_rows"]
            if route_meta is not None
            else (min(INPUT_ROWS, shape.tokens) if INPUT_ROWS else None)
        ),
        route_metadata=route_meta,
    )


# --------------------------------------------------------------------------
# Weights and the reference
# --------------------------------------------------------------------------


def prepare_weights(shape, rank, device, *, seed, gate_up_w1=False):
    """Random FP4 w1/w2 with E8M0 scales, in the operator's packed layouts.

    gate_up_w1 also lays the same w1 out gate/up interleaved for the a8w4
    small-op fused_moe (INTERLEAVE gating)."""
    import torch

    from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode
    from aiter.ops.quant import per_1x32_f4_quant
    from aiter.ops.shuffle import (
        shuffle_scale_a16w4,
        shuffle_weight_a16w4,
    )

    generator = torch.Generator(device=device).manual_seed(90_000 + rank + seed - 1234)
    # One BF16 source at a time: holding both while FP4 quantization builds its
    # FP32 workspace costs several GiB of peak memory.
    w1 = torch.randn(
        (shape.local_experts, 2 * shape.inter, shape.hidden),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    w1.mul_(shape.hidden**-0.25)
    w1q, w1s = per_1x32_f4_quant(w1, shuffle=False)
    del w1
    w1g = w1gs = None
    if gate_up_w1:
        w1g = shuffle_weight_a16w4(w1q, 16, True)
        w1gs = shuffle_scale_a16w4(w1s, shape.local_experts, True)
    torch.cuda.empty_cache()
    w2 = torch.randn(
        (shape.local_experts, shape.hidden, shape.inter),
        dtype=torch.bfloat16,
        device=device,
        generator=generator,
    )
    w2.mul_(shape.inter**-0.25)
    w2q, w2s = per_1x32_f4_quant(w2, shuffle=False)
    del w2
    torch.cuda.empty_cache()
    return Weights(*MegaMoEInternode.prepare_weights(w1q, w1s, w2q, w2s), w1g, w1gs)


def prepare_expert_weights(shape, logical_experts, device, *, seed):
    """--redundant: FP4 w1/w2 of the listed logical experts, slot i = expert
    logical_experts[i].  Every expert draws from its own generator, so a replica
    is a bit-exact copy of its home expert on any rank (the 1x32 quantization is
    row-local), and the reference's logical weights are the same values."""
    import torch

    from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode
    from aiter.ops.quant import per_1x32_f4_quant

    gens = [
        torch.Generator(device=device).manual_seed(190_000 + 7919 * (1 + e) + seed - 1234)
        for e in logical_experts
    ]

    def draw(rows, cols, scale):
        w = torch.empty(
            (len(gens), rows, cols), dtype=torch.bfloat16, device=device
        )
        for i, g in enumerate(gens):
            w[i].normal_(generator=g)
        return w.mul_(scale)

    w1 = draw(2 * shape.inter, shape.hidden, shape.hidden**-0.25)
    w1q, w1s = per_1x32_f4_quant(w1, shuffle=False)
    del w1
    torch.cuda.empty_cache()
    w2 = draw(shape.hidden, shape.inter, shape.inter**-0.25)
    w2q, w2s = per_1x32_f4_quant(w2, shuffle=False)
    del w2
    torch.cuda.empty_cache()
    return Weights(*MegaMoEInternode.prepare_weights(w1q, w1s, w2q, w2s))


def prepare_shared_weights(shape, n, device, *, seed):
    """--fused-shared-experts: FP4 w1/w2 of n shared experts in the operator's
    layouts (the same values on every rank), plus the gate/up interleaved w1
    the fused_moe baseline reads."""
    import torch

    from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode
    from aiter.ops.quant import per_1x32_f4_quant
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    gens = [
        torch.Generator(device=device).manual_seed(290_000 + 7919 * (1 + j) + seed - 1234)
        for j in range(n)
    ]

    def draw(rows, cols, scale):
        w = torch.empty((n, rows, cols), dtype=torch.bfloat16, device=device)
        for i, g in enumerate(gens):
            w[i].normal_(generator=g)
        return w.mul_(scale)

    w1q, w1s = per_1x32_f4_quant(draw(2 * shape.inter, shape.hidden, shape.hidden**-0.25),
                                 shuffle=False)
    w2q, w2s = per_1x32_f4_quant(draw(shape.hidden, shape.inter, shape.inter**-0.25),
                                 shuffle=False)
    w1g = shuffle_weight_a16w4(w1q, 16, True)
    w1gs = shuffle_scale_a16w4(w1s, n, True)
    torch.cuda.empty_cache()
    return Weights(*MegaMoEInternode.prepare_weights(w1q, w1s, w2q, w2s), w1g, w1gs)


def dense_mx_weights(weights, e, h, k):
    """FP32 [e, 2k, h] w1 and [e, h, k] w2 from the operator's preshuffled MXFP4
    weights and E8M0 scales (inverse of MegaMoEInternode.prepare_weights)."""
    import torch

    from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

    w1, s1, w2, s2 = (w.view(torch.uint8) for w in weights)
    q1 = (
        w1.reshape(e, 2 * k // 16, h // 64, 2, 16, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
        .reshape(e, 2 * k, h // 2)
    )
    q2 = (
        w2.reshape(e, h // 16, k // 128, 4, 16, 16)
        .permute(0, 1, 4, 2, 3, 5)
        .contiguous()
        .reshape(e, h, k // 2)
    )
    sc1 = (
        s1.reshape(e * 2 * k // 32, h // 256, 4, 16, 2, 2)
        .permute(0, 5, 3, 1, 4, 2)
        .contiguous()
        .reshape(e, 2 * k, h // 32)
    )
    sc2 = (
        s2.reshape(e, h // 32, k // 256, 4, 16, 2, 2)
        .permute(0, 1, 6, 4, 2, 5, 3)
        .contiguous()
        .reshape(e, h, k // 32)
    )
    return (
        mxfp4_to_f32(q1) * e8m0_to_f32(sc1).repeat_interleave(32, dim=-1),
        mxfp4_to_f32(q2) * e8m0_to_f32(sc2).repeat_interleave(32, dim=-1),
    )


def reference_activation(gate, up, activation, swiglu_limit, situ_beta, situ_linear_beta):
    """The expert activation in FP32, as the kernels apply it."""
    import torch

    if activation == "situv2":
        return (
            situ_beta
            * torch.tanh(gate / situ_beta)
            * torch.sigmoid(gate)
            * situ_linear_beta
            * torch.tanh(up / situ_linear_beta)
        )
    if swiglu_limit > 0:
        gate, up = gate.clamp(max=swiglu_limit), up.clamp(-swiglu_limit, swiglu_limit)
    if activation == "swigluoai":
        return gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
    return gate * torch.sigmoid(gate) * up


def coalesce_reference_routes(ids, weights, *, experts_per_rank, num_experts):
    """Make expert IDs unique per token while keeping each expert's contribution.

    Valid because the weights apply after the expert MLP:
    sum_s w_s * F_e(x) == (sum_s w_s) * F_e(x).  The first slot of an expert
    gets the summed weight; repeats become unused experts of the SAME rank with
    zero weight, so every slot's owner (MORI's rank/node dedup) is unchanged.
    For the eager reference only, never a candidate input.
    """
    if experts_per_rank < 1 or num_experts % experts_per_rank:
        raise ValueError("invalid expert partition")
    result_ids, result_weights = [], []
    for row_ids, row_weights in zip(ids, weights, strict=True):
        out_ids, out_weights = list(row_ids), list(row_weights)
        used = set(row_ids)
        slots_by_expert = {}
        for slot, expert in enumerate(row_ids):
            slots_by_expert.setdefault(expert, []).append(slot)
        for expert, slots in slots_by_expert.items():
            out_weights[slots[0]] = math.fsum(row_weights[s] for s in slots)
            for slot in slots[1:]:
                begin = expert // experts_per_rank * experts_per_rank
                spare = next(
                    (
                        e
                        for e in range(begin, begin + experts_per_rank)
                        if e not in used
                    ),
                    None,
                )
                if spare is None:
                    raise ValueError("no unused same-rank expert for zero-weight slot")
                used.add(spare)
                out_ids[slot], out_weights[slot] = spare, 0.0
        result_ids.append(out_ids)
        result_weights.append(out_weights)
    return result_ids, result_weights


# --------------------------------------------------------------------------
# Tile configuration and the kernel-name guard
# --------------------------------------------------------------------------


def stage2_tile(net, tpr, s1, *, quant="a4w4", gpus_per_node=8):
    """GEMM2 (kernel1) tile and the layout-derived decisions, resolved exactly
    as the operator does."""
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
    from aiter.ops.flydsl.kernels.mega_moe_internode.layout import (
        dispatch_ready_chunks_for,
    )
    from aiter.ops.flydsl.kernels.mega_moe_internode.mega_moe_internode_config import (
        lookup_tune,
        select_gemm2_a_look,
        select_gemm2_bm,
        select_gemm2_bn,
        select_gemm2_grid,
        select_gemm2_tail,
        select_gemm2_w2_nt,
        select_p1dyn,
        select_pad_skip,
        select_stage2_sdma,
    )

    tuned = lookup_tune(
        gfx=get_gfx_runtime(),
        cu_num=get_cu_num(),
        token=tpr * net["topk"],
        model_dim=net["model_dim"],
        inter_dim=net["inter_dim"],
        expert=net["experts"] // EP_SIZE,
        topk=net["topk"],
        quant=quant,
        world_size=EP_SIZE,
        gpus_per_node=gpus_per_node,
    )
    bn, bn_source = select_gemm2_bn(tuned)
    cu, cu_source = select_gemm2_grid(tuned)
    source = (
        bn_source
        if bn_source == cu_source
        else f"gemm2_bn={bn_source},gemm2_cu={cu_source}"
    )
    remote_first = bool(s1["split_local"])
    sdma, comm_source = select_stage2_sdma(tpr, tuned)
    sdma = sdma and remote_first and gpus_per_node == 8
    bm, _ = select_gemm2_bm(
        tuned, tile_group=s1["tile_group"], remote_first=remote_first, sdma=sdma
    )
    pad_skip = select_pad_skip(
        tile_group=s1["tile_group"], split_local=remote_first, gemm2_bm=bm
    )
    # Stage1 rail dispatch chunks: two nodes, one ready word per QP (num_qp 4).
    nodes = EP_SIZE // gpus_per_node
    dch = (
        dispatch_ready_chunks_for(tpr, 4, nodes)
        if min(4, gpus_per_node - 1) == 4
        else 1
    )
    # 0 means kernel1 launches the operator's worker_blocks (256) CTAs.
    return {
        "gemm2_bm": bm,
        "gemm2_bn": bn,
        "gemm2_cu": cu,
        "grid": cu or 256,
        "intra_comm": ("sdma" if sdma else "xgmi") if remote_first else "-",
        "comm_source": comm_source,
        "source": source,
        # Derived from the layout and shape (no table column, no env).
        "pad_skip": pad_skip,
        "g2_tail": select_gemm2_tail(
            gemm2_bm=bm, gemm2_bn=bn, sdma=sdma, pad_skip=pad_skip
        ),
        "w2_nt": select_gemm2_w2_nt(
            mtpr=tpr,
            topk=net["topk"],
            local_experts=net["experts"] // EP_SIZE,
            remote_first=remote_first,
            gemm2_bm=bm,
        ),
        "a_look": select_gemm2_a_look(bm) if bm != 128 else 0,
        "p1dyn": select_p1dyn(split_local=remote_first, sdma=sdma),
        "dispatch_chunks": dch,
    }


def tile_fragments(tile):
    """(must contain, must not contain) kernel-name fragments for a tile config."""
    g = tile["tile_group"]
    # The first GMM1 ticket (8) is a kernel constant: always _cf8.
    # _slg / _nsl stands for split_local together with its companion switches.
    has = ([f"_tg{g}"] if g != 1 else []) + [
        "_cf8",
        f"_fos{tile['fanout_ctas_per_dest']}",
        "_slg" if tile["split_local"] else "_nsl",
    ]
    lacks = ([] if g != 1 else ["_tg"]) + [
        "_gbn",
        "_nsl" if tile["split_local"] else "_slg",
    ]
    return has, lacks


def check_fused_config(stage1_name, stage2_names, comm_quant, tile, s2tile):
    """Kernel-name guard.  stage2_names come from the profiler (None without it)."""
    problems = []
    has, lacks = tile_fragments(tile)
    missing = [f for f in has if f not in stage1_name]
    if missing:
        problems.append(f"fused_stage1 missing {missing}")
    extra = [f for f in lacks if f in stage1_name]
    if extra:
        problems.append(f"fused_stage1 has {extra}, tile config {tile}")
    # The layout-derived decisions reach the kernels (their name fragments).
    if s2tile.get("pad_skip") is not None and ("_psk" in stage1_name) != s2tile["pad_skip"]:
        problems.append(f"fused_stage1 _psk != pad_skip {s2tile['pad_skip']}")
    dch = s2tile.get("dispatch_chunks")
    if dch is not None and dch > 1 and f"_dch{dch}" not in stage1_name:
        problems.append(f"fused_stage1 missing _dch{dch}")
    if dch == 1 and "_dch" in stage1_name:
        problems.append("fused_stage1 has _dch, expected dispatch_chunks 1")
    if stage2_names is None:
        return problems
    # A fused stage2 kernel carries both names: megamoe_s2f_<k1>__<k2>.
    split = []
    for n in stage2_names:
        if n.startswith("megamoe_one_"):
            # megamoe_one_<stage1>__<k1>__<k2>: Stage1 is checked by name above.
            split += ["megamoe_" + x for x in n[len("megamoe_one_") :].split("__")[1:]]
            split.append("")  # count as fused (grid = resident CTAs)
        elif n.startswith("megamoe_s2f_"):
            a, _, b = n[len("megamoe_s2f_") :].partition("__")
            split += ["megamoe_" + a, "megamoe_" + b]
        else:
            split.append(n)
    fused_s2 = len(split) != len(stage2_names)
    stage2_names = split
    k2 = [n for n in stage2_names if n.startswith("megamoe_k2")]
    if len(k2) != 1:
        problems.append(f"expected one megamoe_k2 kernel, got {k2}")
    elif ("_qr8" in k2[0]) != (comm_quant == "fp8"):
        problems.append(f"k2 rail fp8 mismatch: {k2[0]}")
    elif s2tile.get("p1dyn") is not None and (
        (f"_p1d{s2tile['p1dyn']}" in k2[0]) != bool(s2tile["p1dyn"])
    ):
        problems.append(f"k2 _p1d != p1dyn {s2tile['p1dyn']}: {k2[0][:90]}")
    k1 = [n for n in stage2_names if n.startswith("megamoe_k1")]
    want = (
        f"_t{s2tile['gemm2_bm']}x{s2tile['gemm2_bn']}x256_",
        f"_cu{s2tile['grid']}_",
    )
    if fused_s2:  # the fused grid is the resident CTA count, not the table's
        want = want[:1]
    if len(k1) != 1:
        problems.append(f"expected one megamoe_k1 kernel, got {k1}")
    elif any(w not in k1[0] for w in want):
        problems.append(
            f"kernel1 missing {[w for w in want if w not in k1[0]]} "
            f"(stage2 tile {s2tile}): {k1[0][:90]}"
        )
    elif s2tile.get("g2_tail") is not None and (
        bool(re.search(r"_tl\d+s\d+", k1[0])) != s2tile["g2_tail"]
        or ("_psk" in k1[0]) != s2tile["pad_skip"]
    ):
        problems.append(
            f"kernel1 _tl/_psk != g2_tail {s2tile['g2_tail']} / pad_skip "
            f"{s2tile['pad_skip']}: {k1[0][:90]}"
        )
    return problems


class TuneLog(logging.Handler):
    """Collect fused_moe 2-stage config selections ('using 2stage ...')."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        msg = record.getMessage()
        if "using 2stage" in msg:
            self.lines.append(msg)

    def take(self, q_dtype_a):
        # The MORI A4W4 reference also calls fused_moe (FP4 activations); only
        # lookups with the small-op's activation dtype count.
        lines = [
            m for m in self.lines if f"'{q_dtype_a}', 'torch.float4_e2m1fn_x2'" in m
        ]
        self.lines = []
        misses = [m for m in lines if "using 2stage default" in m]
        return {
            "hits": len(lines) - len(misses),
            "misses": len(misses),
            "example": (misses or lines or [""])[0][:300],
        }


# --------------------------------------------------------------------------
# Paths: the fused operator and the MORI small-op baselines
# --------------------------------------------------------------------------


# The CCO Communicator is per process: every operator of the run borrows it and
# only creates/frees its own window.  Rebuilding it per case hangs the second
# case on the GPU.  Its symmetric memory is pooled too: after ccoMemFree a new
# ccoMemAlloc runs out of VMM after about two TPR512 windows, so the pool keeps
# one block and only replaces it with a larger one.
class _BorrowedMemory:
    def __init__(self, memory):
        self._memory = memory

    @property
    def ptr(self):
        return self._memory.ptr

    @property
    def size(self):
        return self._memory.size

    def close(self):
        pass


class PooledCommunicator:
    def __init__(
        self, rank, world, per_rank_vmm=16 * 1024**3, *, multiple_windows=False
    ):
        import torch.distributed as dist
        from mori.cco import Communicator, UniqueId

        payload = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
        dist.broadcast_object_list(payload, src=0)
        self._comm = Communicator.init(
            world, rank, UniqueId.from_bytes(payload[0]), per_rank_vmm=per_rank_vmm
        )
        self._memory = None
        self._multiple_windows = multiple_windows
        self._memories = []
        self._next_allocation = 0
        # What the operator being built asked of this communicator.
        self.requested = []
        self.dev_comms = 0

    def begin_allocations(self):
        # Operators register/deregister collectively in the same plan order.
        # Each simultaneous window needs its own allocation; reset only after
        # the previous operator has released its windows and graphs.
        self._next_allocation = 0
        self.requested = []
        self.dev_comms = 0

    def __getattr__(self, name):
        return getattr(self._comm, name)

    def create_dev_comm(self, *args, **kwargs):
        self.dev_comms += 1
        return self._comm.create_dev_comm(*args, **kwargs)

    def alloc_mem(self, size):
        self.requested.append(int(size))
        if self._multiple_windows:
            index = self._next_allocation
            self._next_allocation += 1
            if index == len(self._memories):
                self._memories.append(self._comm.alloc_mem(int(size)))
            elif self._memories[index].size < int(size):
                self._memories[index].close()
                self._memories[index] = self._comm.alloc_mem(int(size))
            return _BorrowedMemory(self._memories[index])
        if self._memory is None or self._memory.size < int(size):
            if self._memory is not None:
                self._memory.close()
            self._memory = self._comm.alloc_mem(int(size))
        return _BorrowedMemory(self._memory)

    def destroy(self):
        for memory in reversed(self._memories):
            memory.close()
        self._memories.clear()
        if self._memory is not None:
            self._memory.close()
            self._memory = None
        self._comm.destroy()


class MoriSmallOp:
    """Quant + MORI dispatch + fused_moe + MORI combine.

    a4w4: FP4 activations on the fused operator's own weights; it is also the
    accuracy reference of the fused path.  a8w4 (DSV4): FP8 activations and
    the operator's FP4 weights with w1 gate/up interleaved.  No fake expert
    slot is appended: fused_moe keys its tune table on topk_ids.shape[1], and
    the EP16 rows of the model tables use the real TopK.
    """

    def __init__(
        self,
        quant,
        shape,
        shared,
        rank,
        *,
        swiglu_limit,
        situ_beta=1.0,
        situ_linear_beta=1.0,
        a8w4_weights=None,
        separated_weights=False,
        mori_kernel="v1_ll",
        mori_num_qp=8,
    ):
        import mori
        import torch

        import aiter
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode

        self.torch, self.quant, self.shape, self.shared = torch, quant, shape, shared
        self.rank = rank
        self.situ_beta = float(situ_beta)
        self.situ_linear_beta = float(situ_linear_beta)
        self._native_a8_reference = quant == "a8w4" and separated_weights
        self.blocks, self.rdma_blocks = MORI_BLOCKS[quant]
        w = shared.prepared_weights
        self.weights = (
            (w.w1, w.w1_scale, w.w2, w.w2_scale)
            if quant == "a4w4" or separated_weights
            else a8w4_weights
        )
        self.activation = {
            "situv2": aiter.ActivationType.Situv2,
            "swigluoai": aiter.ActivationType.Swiglu,
        }.get(shape.activation, aiter.ActivationType.Silu)
        self.gate_mode = (
            GateMode.SEPARATED.value
            if quant == "a4w4" or separated_weights
            else GateMode.INTERLEAVE.value
        )
        if quant == "a4w4":
            from aiter.ops.quant import dynamic_per_group_scaled_quant

            self._quant_op = dynamic_per_group_scaled_quant
            data_type = shared.a_quant.dtype
        else:
            from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant

            self._quant_op = per_1x32_mx_quant
            data_type = torch.float8_e4m3fn
        self.swiglu_limit = float(swiglu_limit)
        self._fused_moe = fused_moe
        self.mori_kernel = mori_kernel
        self.mori_comm = None
        self.mori_config = None
        if mori_kernel == "v2_ll":
            import torch.distributed as dist
            from mori.cco import Communicator
            from mori.ops.dispatch_combine_v2 import (
                EpDispatchCombineConfig,
                EpDispatchCombineOp,
            )

            if quant != "a8w4":
                raise ValueError("MORI V2LL test path requires FP8 dispatch (a8w4)")
            uid = [Communicator.get_unique_id() if rank == 0 else None]
            dist.broadcast_object_list(uid, src=0)
            window_bytes = EP_SIZE * shape.tokens * shape.hidden * 8 + (1 << 24)
            self.mori_comm = Communicator.init(
                EP_SIZE, rank, uid[0], per_rank_vmm=2 * window_bytes + (1 << 28)
            )
            try:
                config = EpDispatchCombineConfig(
                    rank=rank,
                    world_size=EP_SIZE,
                    gpu_per_node=GPUS_PER_NODE,
                    hidden_dim=shape.hidden,
                    max_num_inp_token_per_rank=shape.tokens,
                    num_experts_per_rank=shape.local_experts,
                    num_experts_per_token=shape.topk,
                    data_type=torch.bfloat16,
                    dispatch_data_type=torch.float8_e4m3fn,
                    combine_data_type=torch.bfloat16,
                    scale_dim=shape.hidden // 32,
                    scale_type_size=1,
                    quant_type="none",
                    internode_kernel="v2_ll",
                    kernel_backend="hip",
                    num_qp_per_pe=mori_num_qp,
                )
                self.op = EpDispatchCombineOp(config, self.mori_comm)
                assert self.op.scale_stride_bytes() == shape.hidden // 32
                self.mori_config = {
                    "kernel": mori_kernel,
                    "num_qp_per_pe": mori_num_qp,
                    "scale_stride_bytes": self.op.scale_stride_bytes(),
                    "resolved": self.op.kernel_config(
                        shape.tokens, shape.tokens
                    )._asdict(),
                }
            except Exception:
                self.mori_comm.destroy()
                self.mori_comm = None
                raise
            if rank == 0:
                print("[MORI_CONFIG] " + json.dumps(self.mori_config), flush=True)
            return
        config = mori.ops.EpDispatchCombineConfig(
            data_type=data_type,
            rank=rank,
            world_size=EP_SIZE,
            hidden_dim=shape.hidden,
            scale_dim=shape.hidden // 32,
            scale_type_size=1,
            max_token_type_size=torch.bfloat16.itemsize,
            max_num_inp_token_per_rank=shape.tokens,
            max_total_recv_tokens=0,
            num_experts_per_rank=shape.local_experts,
            num_experts_per_token=shape.topk,
            kernel_type=mori.ops.EpDispatchCombineKernelType.InterNodeV1LL,
            warp_num_per_block=8,
            block_num=self.blocks,
            rdma_block_num=self.rdma_blocks,
            gpu_per_node=GPUS_PER_NODE,
            quant_type="none",
        )
        self.op = mori.ops.EpDispatchCombineOp(config)

    def forward(self, *, coalesce_duplicates=False):
        torch, shared = self.torch, self.shared
        tokens = (
            shared.input_rows if shared.input_rows is not None else self.shape.tokens
        )
        route_ids = shared.topk_ids[:tokens]
        route_weights = shared.route_weights[:tokens]
        if coalesce_duplicates:
            # The reference sorter keeps one slot per (token, expert), so repeated
            # expert IDs lose contributions; the eager reference sums their
            # weights instead (valid since doweight_stage1=False).  The candidate
            # keeps the original slots.
            ids, weights = coalesce_reference_routes(
                route_ids.cpu().tolist(),
                route_weights.cpu().tolist(),
                experts_per_rank=self.shape.local_experts,
                num_experts=self.shape.experts,
            )
            route_ids = torch.tensor(
                ids, dtype=route_ids.dtype, device=route_ids.device
            )
            route_weights = torch.tensor(
                weights, dtype=route_weights.dtype, device=route_weights.device
            )
        if self.quant == "a4w4":
            self._quant_op(
                shared.a_quant[:tokens],
                shared.x[:tokens],
                shared.a_scale[:tokens],
                32,
                shuffle_scale=False,
            )
            x_q, x_scale = shared.a_quant[:tokens], shared.a_scale[:tokens]
        else:
            x_q, x_scale = self._quant_op(shared.x[:tokens], quant_mode="fp8")
        if self.mori_kernel == "v2_ll":
            dispatched, recv_weights, recv_scales, recv_ids, recv_tokens, routing = (
                self.op.dispatch(
                    x_q,
                    route_weights,
                    x_scale,
                    route_ids,
                    return_routing=True,
                    max_num_inp_token_across_ranks=tokens,
                )
            )
            recv_scales = recv_scales.view(torch.uint8)
        else:
            dispatched, recv_weights, recv_scales, recv_ids, recv_tokens = (
                self.op.dispatch(
                    x_q,
                    route_weights,
                    x_scale,
                    route_ids,
                    block_num=self.blocks,
                    rdma_block_num=self.rdma_blocks,
                    warp_per_block=8,
                )
            )
        w1, w1_scale, w2, w2_scale = self.weights
        import aiter

        if self._native_a8_reference:
            local_out = self._reference_a8(
                dispatched, recv_scales, recv_ids, recv_weights, recv_tokens
            )
        else:
            local_out = self._fused_moe(
                dispatched,
                w1,
                w2,
                recv_weights,
                recv_ids,
                shared.local_expert_mask,
                activation=self.activation,
                quant_type=aiter.QuantType.per_1x32,
                doweight_stage1=False,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                a1_scale=recv_scales,
                num_local_tokens=recv_tokens,
                dtype=torch.bfloat16,
                swiglu_limit=self.swiglu_limit,
                gate_mode=self.gate_mode,
                **(
                    # Explicit coefficients keep the reference independent of
                    # the selected fused_moe kernel's SiTU defaults.
                    {"beta": self.situ_beta, "linear_beta": self.situ_linear_beta}
                    if self.shape.activation == "situv2"
                    else {}
                ),
            )
        if self.mori_kernel == "v2_ll":
            result = self.op.combine(local_out, None, route_ids, routing=routing)
        else:
            result = self.op.combine(
                local_out,
                None,
                route_ids,
                block_num=self.blocks,
                rdma_block_num=self.rdma_blocks,
                warp_per_block=4,
            )
        return result[0] if isinstance(result, tuple) else result

    def close(self):
        if self.mori_comm is not None:
            self.op.close()
            self.mori_comm.destroy()
            self.mori_comm = None

    def _reference_a8(self, dispatched, scales, ids, weights, num_tokens):
        """Independent FP32 matmuls on the candidate's quantized weights.

        The small-op selector uses FP4 for separated SiLU weights, so it
        cannot serve as a native A8 reference for this ABI. MORI retains
        dispatch/combine ownership; PyTorch checks the expert MLP arithmetic.
        """
        from aiter.utility.fp4_utils import e8m0_to_f32

        torch, shape = self.torch, self.shape
        e, h, k = shape.local_experts, shape.hidden, shape.inter
        if not hasattr(self, "_reference_dense_weights"):
            self._reference_dense_weights = dense_mx_weights(self.weights, e, h, k)
        w1, w2 = self._reference_dense_weights
        n = int(num_tokens.item()) if hasattr(num_tokens, "item") else int(num_tokens)
        x = dispatched[:n].float() * e8m0_to_f32(scales[:n]).repeat_interleave(
            32, dim=-1
        )
        out = torch.zeros(
            (dispatched.shape[0], h), dtype=torch.float32, device=dispatched.device
        )
        for expert in range(e):
            row, slot = torch.where(ids[:n] == self.rank * e + expert)
            if row.numel() == 0:
                continue
            gate, up = (x[row] @ w1[expert].T).chunk(2, dim=-1)
            activated = reference_activation(
                gate, up, shape.activation, self.swiglu_limit, self.situ_beta,
                self.situ_linear_beta)
            aq, asc = self._quant_op(activated.bfloat16(), quant_mode="fp8")
            a = aq.float() * e8m0_to_f32(asc).repeat_interleave(32, dim=-1)
            values = ((a @ w2[expert].T) * weights[row, slot, None]).bfloat16().float()
            out.index_add_(0, row, values)
        return out.bfloat16()


# --------------------------------------------------------------------------
# Graph capture, timing and the profiler breakdown
# --------------------------------------------------------------------------


def capture_graph(torch, dist, fn, device):
    """One forward per replay, captured on a side stream after three warm calls."""
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    return graph, output


def time_replays(torch, dist, graph, device, warmup, iters):
    """Full-forward GPU event samples in microseconds, identical for both paths."""
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize(device)
    dist.barrier()
    samples = []
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end) * 1000)
    dist.barrier()
    return samples


def kernel_class(name):
    if name.startswith("megamoe_one_"):  # Stage1 + fused stage2 in one launch
        return "one"
    if "megamoe_stage1" in name:
        return "stage1"
    if name.startswith("megamoe_k1"):  # fused kernel1: GEMM2 + push
        return "gemm2"
    if name.startswith("megamoe_k2"):  # fused kernel2: node reduce + rail + combine
        return "k2"
    if name.startswith("megamoe_s2f_"):  # kernel1 + kernel2 in one launch
        return "stage2"
    if "quant" in name:
        return "quant"
    return "other"


REPLAY_MARK = re.compile(r"megamoe_replay(\d+)$")


def profile_breakdown(torch, dist, graph, device, replays, tail, trace_file):
    """Stage durations from the same complete replay with minimum kernel sum.

    Select within the last ``tail`` replays on each rank. Stage2 includes
    GEMM2 and combine; its kernel sum excludes gaps between separate launches.
    The quant + Stage1 + Stage2 sum is a profiled measurement; the independent
    GPU-event total is used for the SmallOp comparison. Incomplete profiler
    replays are skipped. Single-kernel mode exposes only its combined duration.
    """
    from torch.profiler import ProfilerActivity, profile, record_function

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        # Profiler startup varies across ranks. Start replays only after every
        # rank has entered its profiler, so setup skew cannot inflate GPU waits.
        dist.barrier()
        for i in range(replays):
            with record_function(f"megamoe_replay{i}"):
                graph.replay()
        torch.cuda.synchronize(device)
    prof.export_chrome_trace(str(trace_file))
    events = json.loads(Path(trace_file).read_text())["traceEvents"]
    windows = []
    for e in events:
        m = REPLAY_MARK.match(e.get("name", ""))
        if (
            m
            and e.get("cat") == "gpu_user_annotation"
            and e.get("ph") == "X"
            and int(m.group(1)) >= replays - tail
        ):
            windows.append((float(e["ts"]), float(e["ts"]) + float(e["dur"])))
    if not windows:
        return (
            None,
            f"profiler recorded none of replays {replays - tail}..{replays - 1}",
        )
    kernels = [e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel"]
    samples, names = [], set()
    for begin, end in windows:
        active = [e for e in kernels if begin <= float(e["ts"]) < end]
        if not active:
            continue
        row = {}
        for e in active:
            key = kernel_class(e["name"])
            row[key] = row.get(key, 0.0) + float(e["dur"])
            names.add(e["name"])
        if "quant" not in row:
            continue
        if "one" in row:
            row["device_total"] = row["quant"] + row["one"]
        elif "stage1" in row and ("stage2" in row or ("gemm2" in row and "k2" in row)):
            if "stage2" not in row:
                row["stage2"] = row["gemm2"] + row["k2"]
            row["device_total"] = row["quant"] + row["stage1"] + row["stage2"]
        else:
            continue
        row["kernel_sum"] = sum(float(e["dur"]) for e in active)
        ends = [float(e["ts"]) + float(e["dur"]) for e in active]
        row["span"] = max(ends) - min(float(e["ts"]) for e in active)
        samples.append(row)
    if not samples:
        return None, "no complete quant/Stage1/Stage2 replay was recorded"
    return min(samples, key=lambda row: row["kernel_sum"]), sorted(names)


def gpu_stats(rank_samples):
    """Global minimum and mean of rank means over the last 20 timed replays.

    Both estimators use replays 21-40 with the default --iters 40.
    Shorter runs use all available samples.
    Keep every sample and the per-replay max-rank statistics for diagnostics.
    """
    if (
        not rank_samples
        or not rank_samples[0]
        or len({len(s) for s in rank_samples}) != 1
    ):
        raise ValueError("GPU samples must be nonempty with equal replay counts")
    count = len(rank_samples[0])
    tail_start = max(0, count - 20)
    tail = [s[tail_start:] for s in rank_samples]
    mins = [min(s) for s in tail]
    means = [statistics.mean(s) for s in tail]
    global_min = min(mins)
    mean = statistics.mean(means)
    slowest = [max(values) for values in zip(*tail)]
    ordered = sorted(slowest)
    position = (len(ordered) - 1) * 0.9
    lower = int(position)
    p90 = ordered[lower] + (
        ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]
    ) * (position - lower)
    return {
        "metric": "full-forward GPU events, including quantization and communication",
        "min": global_min,
        "global_min": global_min,
        "min_sample_window_1based": [tail_start + 1, count],
        "min_aggregation": "minimum across all ranks and retained replays",
        "mean": mean,
        "mean_of_rank_means": mean,
        "mean_sample_window_1based": [tail_start + 1, count],
        "mean_aggregation": "mean across ranks of each rank's mean",
        "sample_window_1based": [tail_start + 1, count],
        "pooled_min": global_min,
        "tail_pooled_min": global_min,
        "tail_sample_window_1based": [tail_start + 1, count],
        "max_rank_p50": statistics.median(slowest),
        "max_rank_p90": p90,
        "max_rank_samples_us": slowest,
        "ranks": [
            {
                "rank": rank,
                "min_us": mins[rank],
                "mean_us": means[rank],
                "samples_us": samples,
            }
            for rank, samples in enumerate(rank_samples)
        ],
    }


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------


class Runner:
    def __init__(self, args, net):
        import torch
        import torch.distributed as dist

        global ROUTE_FILE, INPUT_ROWS
        INPUT_ROWS = args.input_rows or None

        self.torch, self.dist, self.args, self.net = torch, dist, args, net
        if args.route_file:
            parts = args.route_file.split(":")  # DIR:KEY:CHUNK[:BALANCE_FROM_KEY[:inv]]
            ROUTE_FILE = (
                parts[0],
                parts[1],
                int(parts[2]),
                parts[3] if len(parts) > 3 else "",
                parts[4] if len(parts) > 4 else "",
            )
        self.out_root = Path(args.out_dir) / args.tag
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.rank, world, self.device = setup_dist(
            str(self.out_root / "preflight"),
            int(args.max_idle_vram_gib * 2**30),
            use_shmem=args.mori_kernel == "v1_ll"
            and ("smallop" in args.paths or args.check),
            max_idle_gpu_use=args.max_idle_gpu_use,
        )
        if world != EP_SIZE:
            raise ValueError(f"expected {EP_SIZE} ranks, got {world}")
        from aiter import logger

        self.tune_log = TuneLog()
        logger.addHandler(self.tune_log)
        self.guard = all(
            item.partition("=")[0] in TILE_ENV_KEYS for item in args.env_set
        )
        self.comm = None  # created by the first fused case
        self._smallop_paths = []
        # Weights depend on the shape only: prepare them once for every case.
        smallop_a8w4 = "smallop" in args.paths and net["smallop_quant"] == "a8w4"
        # --redundant: per-placement physical weights and the logical reference
        # weights, built on first use (redundant_setup).
        self._redundant = {}
        self.weights = None
        if not args.redundant:
            self.weights = prepare_weights(
                self.shape(1),
                self.rank,
                self.device,
                seed=args.seed,
                gate_up_w1=smallop_a8w4,
            )
        # The a8w4 small-op runs the operator's own weight values: gate/up
        # interleaved w1, and the A16W4 w2 both paths read.
        w = self.weights
        self.a8w4_weights = (
            (w.w1_gate_up, w.w1_gate_up_scale, w.w2, w.w2_scale)
            if smallop_a8w4
            else None
        )
        # --fused-shared-experts: N_MAX shared experts bound, N used per call.
        self.sh_n = args.fused_shared_experts
        self.sh_weights = self._sh_dense = self._sh_wts = None
        if self.sh_n:
            self.sh_n_max = max(self.sh_n, 2)
            self.sh_weights = prepare_shared_weights(
                self.shape(1), self.sh_n_max, self.device, seed=args.seed)
        self.results = []

    # ---- fused shared experts ---------------------------------------------

    def fwd(self, op, x, wts, ids, **kw):
        """op.forward with this run's shared experts (rows = x's rows)."""
        if self.sh_n and getattr(op, "shared_n_max", 0):
            kw.update(fused_shared_experts=self.sh_n, shared_wts=self._sh_wts[: x.shape[0]])
        return op.forward(x, wts, ids, **kw)

    def fwd_prequant(self, op, q, scales, wts, ids, **kw):
        if self.sh_n and getattr(op, "shared_n_max", 0):
            kw.update(fused_shared_experts=self.sh_n, shared_wts=self._sh_wts[: q.shape[0]])
        return op.forward_prequant(q, scales, wts, ids, **kw)

    def replica_routing(self, shape, ids, wts):
        """LOCAL_REPLICA input: routed r*epr+x -> r*(epr+N)+x, then the N shared
        experts as this rank's last N slots, their weights appended."""
        torch, n, epr = self.torch, self.sh_n, shape.local_experts
        slots = epr + n
        q = torch.div(ids, epr, rounding_mode="floor")
        routed = torch.where(ids >= 0, q * slots + ids - q * epr, ids)
        sh = (self.rank * slots + epr + torch.arange(n, device=ids.device, dtype=ids.dtype))
        rep_ids = torch.cat([routed, sh.expand(ids.shape[0], n)], dim=1).contiguous()
        rep_wts = torch.cat([wts, self._sh_wts[: wts.shape[0]]], dim=1).contiguous()
        return rep_ids, rep_wts

    def shared_term(self, shape, x, quant):
        """FP32 sum over j of bf16(w[:, j] * W2_j(requant(act(W1_j(MX x))))), j ascending."""
        torch = self.torch
        from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
        from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

        h, k = shape.hidden, shape.inter
        if self._sh_dense is None:
            self._sh_dense = dense_mx_weights(
                (self.sh_weights.w1, self.sh_weights.w1_scale, self.sh_weights.w2,
                 self.sh_weights.w2_scale), self.sh_n_max, h, k)
        w1, w2 = self._sh_dense
        rows = int(x.shape[0])
        total = torch.zeros((rows, h), dtype=torch.float32, device=x.device)
        if rows == 0:
            return total
        mode = "fp8" if quant == "a8w4" else "fp4"

        def deq(q, s):
            s = e8m0_to_f32(s.view(torch.uint8)[:, : q.shape[1] * (1 if mode == "fp8" else 2) // 32])
            v = q.float() if mode == "fp8" else mxfp4_to_f32(q.view(torch.uint8))
            return v * s.repeat_interleave(32, dim=-1)

        xq, xs = per_1x32_mx_quant(x, quant_mode=mode)
        xf = deq(xq, xs)
        for j in range(self.sh_n):
            gate, up = (xf @ w1[j].T).chunk(2, dim=-1)
            act = reference_activation(
                gate, up, shape.activation, self.net["swiglu_limit"], self.args.situ_beta,
                self.args.situ_linear_beta)
            aq, asc = per_1x32_mx_quant(act.bfloat16(), quant_mode=mode)
            total += ((deq(aq, asc) @ w2[j].T) * self._sh_wts[:rows, j, None]).bfloat16().float()
        return total

    def redundant_setup(self, fixture):
        """--redundant: (placement, physical weights, logical weights, logical mask)."""
        import dataclasses

        torch, net, args = self.torch, self.net, self.args
        kind = {"hot-rank0-rep": "hot0", "hot-rank0-eplb": "hot0_eplb"}.get(
            fixture, "ring"
        )
        if kind not in self._redundant:
            placement = Placement(
                kind,
                net["logical_experts"],
                EP_SIZE,
                args.redundant,
                GPUS_PER_NODE,
                self.device,
            )
            if placement.physical != net["experts"]:
                raise AssertionError("placement and network disagree on experts")
            shape = self.shape(1)
            logical_shape = dataclasses.replace(shape, experts=net["logical_experts"])
            if "logical" not in self._redundant:
                lpr = logical_shape.local_experts
                mask = torch.zeros(
                    logical_shape.experts, dtype=torch.int32, device=self.device
                )
                mask[self.rank * lpr : (self.rank + 1) * lpr] = 1
                self._redundant["logical"] = (
                    prepare_expert_weights(
                        shape,
                        list(range(self.rank * lpr, (self.rank + 1) * lpr)),
                        self.device,
                        seed=args.seed,
                    ),
                    mask,
                )
            self._redundant[kind] = (
                placement,
                prepare_expert_weights(
                    shape, placement.rank_logical(self.rank), self.device, seed=args.seed
                ),
            )
            self.log(f"[REDUNDANT] placement {json.dumps(placement.describe())}")
        placement, weights = self._redundant[kind]
        return placement, weights, *self._redundant["logical"]

    def shape(self, tpr):
        net = self.net
        shape = Shape(
            tokens=tpr,
            hidden=net["model_dim"],
            inter=net["inter_dim"],
            experts=net["experts"],
            topk=net["topk"],
            ep_size=EP_SIZE,
            gpus_per_node=GPUS_PER_NODE,
            activation=net["activation"],
        )
        shape.validate()
        return shape

    def make_smallop(self, *args, **kwargs):
        path = MoriSmallOp(
            *args,
            mori_kernel=self.args.mori_kernel,
            mori_num_qp=self.args.mori_num_qp,
            **kwargs,
        )
        self._smallop_paths.append(path)
        return path

    def log(self, msg):
        if self.rank == 0:
            print(msg, flush=True)

    def gather(self, obj):
        rows = [None] * EP_SIZE
        self.dist.all_gather_object(rows, obj)
        return rows

    def rel_l2(self, label, reference, actual, threshold):
        """Rank-max relL2; every rank gets the same value, so the same verdict."""
        torch = self.torch
        ref, out = reference.float(), actual.float()
        value = float((out - ref).norm() / ref.norm().clamp_min(1e-12))
        if not (torch.isfinite(ref).all() and torch.isfinite(out).all()):
            value = float("inf")
        worst = torch.tensor(value, dtype=torch.float64)
        self.dist.all_reduce(worst, op=self.dist.ReduceOp.MAX)
        value = float(worst.item())
        return {
            "label": label,
            "rel_l2": value,
            "threshold": threshold,
            "ok": value < threshold,
        }

    def check_routes(self, shape, shared, fixture, cap):
        torch, epr = self.torch, shape.local_experts
        ids = shared.topk_ids.long()
        valid = ids >= 0  # -1 = invalid slot (no route)
        owners = torch.div(ids.clamp_min(0), epr, rounding_mode="floor")
        per_rank = torch.zeros(
            (shape.tokens, EP_SIZE), dtype=torch.int64, device=owners.device
        )
        per_rank.scatter_add_(1, owners, valid.long())
        if int(per_rank.max()) > cap:
            raise ValueError(
                f"{fixture}: {int(per_rank.max())} routes to one rank, cap {cap}"
            )
        if fixture == "eplb":
            counts = torch.bincount(
                shared.topk_ids.flatten().long(), minlength=shape.experts
            ).cpu()
            self.dist.all_reduce(counts)
            per_rank = counts.view(EP_SIZE, epr)
            if shared.placement is not None:
                # A balanced logical routing on the ring placement: every rank
                # gives R home experts' halves away and takes R halves back.
                totals = per_rank.sum(1).float()
                if float(totals.max() / totals.mean()) > 1.10:
                    raise AssertionError(
                        f"eplb physical routes not balanced: {totals.tolist()}"
                    )
                return
            padded = (per_rank + 31) // 32 * 32
            if (
                len(set(per_rank.sum(1).tolist())) != 1
                or len(set(padded.sum(1).tolist())) != 1
                or len({tuple(sorted(r)) for r in per_rank.tolist()}) != 1
            ):
                raise AssertionError("eplb inputs are not balanced across ranks")

    # ---- one case ---------------------------------------------------------

    def run_case(self, tpr, fixture):
        args, net = self.args, self.net
        shape = self.shape(tpr)
        route, cap = fixture_route(fixture, shape.topk)
        rec = {"tpr": tpr, "fixture": fixture}
        ref_shared = None
        if args.redundant:
            import dataclasses

            # The routing is drawn over the logical experts, then each (token,
            # slot) picks one physical copy; the reference sees logical ids.
            placement, phys_w, logical_w, logical_mask = self.redundant_setup(fixture)
            logical_shape = dataclasses.replace(shape, experts=net["logical_experts"])
            shared = shared_inputs(
                logical_shape,
                self.rank,
                self.device,
                route_pattern=route,
                seed=args.seed,
                prepared_weights=phys_w,
            )
            shared.logical_ids = shared.topk_ids
            shared.placement = placement
            shared.topk_ids = placement.to_physical(
                shared.logical_ids, args.replica_select, seed=args.seed + 7 + self.rank
            ).contiguous()
            mask = self.torch.zeros(
                shape.experts, dtype=self.torch.int32, device=self.device
            )
            mask[self.rank * shape.local_experts : (self.rank + 1) * shape.local_experts] = 1
            shared.local_expert_mask = mask
            ref_shared = LogicalView(shared, placement, logical_w, logical_mask)
            # A token may now send two slots to one rank (a replica next to
            # another slot's home rank); the operator takes up to topk.
            cap = shape.topk
            lv = shared.logical_ids[shared.logical_ids >= 0].long()
            logical_recv = self.torch.bincount(
                lv // logical_shape.local_experts, minlength=EP_SIZE
            ).cpu()
            self.dist.all_reduce(logical_recv)
            lmean = float(logical_recv.sum()) / EP_SIZE
            rec["redundant"] = {
                **placement.describe(),
                "replica_select": args.replica_select,
                "logical_routes_per_rank": logical_recv.tolist(),
                "logical_max_mean": float(logical_recv.max()) / lmean if lmean else 0.0,
            }
        else:
            shared = shared_inputs(
                shape,
                self.rank,
                self.device,
                route_pattern=route,
                seed=args.seed,
                prepared_weights=self.weights,
            )
        self.check_routes(shape, shared, fixture, cap)
        valid_ids = shared.topk_ids[shared.topk_ids >= 0].long()
        received = self.torch.bincount(
            valid_ids // shape.local_experts, minlength=EP_SIZE
        ).cpu()
        self.dist.all_reduce(received)
        mean_load = float(received.sum()) / EP_SIZE
        rec["receive_load"] = {
            "routes_per_rank": received.tolist(),
            "max_mean": float(received.max()) / mean_load if mean_load else 0.0,
        }
        # GEMM work per rank: experts with rows (each reads its whole W1/W2)
        # and their 32-row arena tiles.
        per_expert = self.torch.bincount(valid_ids, minlength=shape.experts).cpu()
        self.dist.all_reduce(per_expert)
        per_expert = per_expert.view(EP_SIZE, shape.local_experts)
        rec["expert_load"] = {
            "active_experts": (per_expert > 0).sum(1).tolist(),
            "tiles32": ((per_expert + 31) // 32).sum(1).tolist(),
            "max_expert_rows": per_expert.max(1).values.tolist(),
        }
        if shared.route_metadata is not None:
            rec["route_ranks"] = self.gather(shared.route_metadata)
        quant = net["smallop_quant"]
        reference = None
        if (args.check and "fused" in args.paths) or (
            quant == "a4w4" and "smallop" in args.paths
        ):
            reference = self.make_smallop(
                args.fused_quant if "fused" in args.paths else "a4w4",
                logical_shape if ref_shared is not None else shape,
                ref_shared if ref_shared is not None else shared,
                self.rank,
                swiglu_limit=net["swiglu_limit"],
                separated_weights=True,
                situ_beta=args.situ_beta,
                situ_linear_beta=args.situ_linear_beta,
            )
        if "fused" in args.paths:
            rec["fused"] = self.run_fused(shape, shared, reference, fixture)
        if "smallop" in args.paths:
            small = (
                reference
                if quant == "a4w4"
                and reference is not None
                and reference.quant == quant
                else self.make_smallop(
                    quant,
                    shape,
                    shared,
                    self.rank,
                    swiglu_limit=net["swiglu_limit"],
                    a8w4_weights=self.a8w4_weights,
                    situ_beta=args.situ_beta,
                    situ_linear_beta=args.situ_linear_beta,
                )
            )
            rec["smallop"] = self.run_smallop(shape, small, fixture)
            del small
        self.torch.cuda.synchronize(self.device)
        self.dist.barrier()
        for path in self._smallop_paths:
            path.close()
        self._smallop_paths.clear()
        del reference, shared
        self.tune_log.lines.clear()
        gc.collect()
        self.torch.cuda.empty_cache()
        return rec

    def run_fused(self, shape, shared, reference, fixture):
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250.arena import (
            _CCO_VMM_GRANULARITY,
            _cco_alloc_bytes,
        )
        from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

        torch, dist, args, device = self.torch, self.dist, self.args, self.device
        tokens = shared.input_rows if shared.input_rows is not None else shape.tokens
        w = shared.prepared_weights
        vmm_args = {
            "world_size": EP_SIZE,
            "gpus_per_node": GPUS_PER_NODE,
            "model_dim": shape.hidden,
            "inter_dim": shape.inter,
            "experts": shape.experts,
            "topk": shape.topk,
            "quant": args.fused_quant,
            "comm_quant": args.comm_quant,
            "max_recv_routes_per_rank": args.max_recv_routes_per_rank,
        }
        if self.comm is None:
            # The pool lives for the whole run and only grows, so it holds at
            # most every TPR's operator at once.
            vmm = sum(
                MegaMoEInternode.required_vmm_bytes(**vmm_args, max_tok_per_rank=t)
                for t in args.tprs
            )
            if args.shared_baseline == "replica":
                # The LOCAL_REPLICA operator: topk+N, epr+N experts per rank.
                rep_args = dict(vmm_args, experts=shape.experts + EP_SIZE * self.sh_n,
                                topk=shape.topk + self.sh_n)
                vmm += sum(
                    MegaMoEInternode.required_vmm_bytes(**rep_args, max_tok_per_rank=t)
                    for t in args.tprs
                )
            # Above TPR 1024 the operator places rail regions in several windows.
            self.comm = PooledCommunicator(
                self.rank,
                EP_SIZE,
                per_rank_vmm=vmm,
                multiple_windows=max(args.tprs) > 1024,
            )

        op = getattr(self, "_route_fused_op", None)
        if op is None:
            self.comm.begin_allocations()
            op = MegaMoEInternode(
                rank=self.rank,
                world_size=EP_SIZE,
                gpus_per_node=GPUS_PER_NODE,
                model_dim=shape.hidden,
                inter_dim=shape.inter,
                experts=shape.experts,
                topk=shape.topk,
                quant=args.fused_quant,
                w1=w.w1,
                w1_scale=w.w1_scale,
                w2=w.w2,
                w2_scale=w.w2_scale,
                max_tok_per_rank=shape.tokens,
                swiglu_limit=self.net["swiglu_limit"],
                act=shape.activation,
                situ_beta=args.situ_beta,
                situ_linear_beta=args.situ_linear_beta,
                comm_quant=args.comm_quant,
                communicator=self.comm,
                max_recv_routes_per_rank=args.max_recv_routes_per_rank,
                **(
                    {}
                    if not self.sh_n
                    else {
                        "shared_w1": self.sh_weights.w1,
                        "shared_w1_scale": self.sh_weights.w1_scale,
                        "shared_w2": self.sh_weights.w2,
                        "shared_w2_scale": self.sh_weights.w2_scale,
                    }
                ),
            )
            need = MegaMoEInternode.required_vmm_bytes(
                **vmm_args, max_tok_per_rank=shape.tokens
            )
            took = (
                sum(
                    _cco_alloc_bytes(n, _CCO_VMM_GRANULARITY)
                    for n in self.comm.requested
                )
                + self.comm.dev_comms * _CCO_VMM_GRANULARITY
            )
            if took > need:
                raise AssertionError(
                    f"TPR {shape.tokens}: operator took {took} B of per_rank_vmm, "
                    f"required_vmm_bytes says {need} B"
                )
            self._vmm_bytes = (need, took)
        reuse_op = getattr(self, "reuse_route_operator", False)
        if reuse_op:
            if op.mtpr != shape.tokens or op.topk != shape.topk:
                raise ValueError("route batch changed the cached operator geometry")
            self._route_fused_op = op
        res = {
            "quant": args.fused_quant,
            "required_vmm_bytes": self._vmm_bytes[0],
            "allocated_vmm_bytes": self._vmm_bytes[1],
            "cco_buffer_layout": op.buffer_layout,
            "gda_context_count": op._gda_context_count,
            "stage2_context_base": op._stage2_context_base,
            "logical_nodes": op.layout.stage1.source_nodes,
            "receive_route_capacity": op.layout.stage1.route_capacity,
            "input_slot_capacity": op.layout.stage1.input_capacity,
            "grouped_input_bytes": op.layout.stage1.region("grouped_input_q").nbytes,
            "act": op.act,
            "situ_beta": op.situ_beta,
            "situ_linear_beta": op.situ_linear_beta,
            "reference": (
                "mori_dispatch_pytorch_a8_mlp_mori_combine"
                if args.fused_quant == "a8w4"
                else "mori_fused_moe"
            ),
            "mori_kernel": args.mori_kernel,
            "mori_config": reference.mori_config if reference is not None else None,
            "stage1_kernel": op.stage1_kernel_name,
            "stage1_tile": dict(op._s1_tile),
            "stage2_tile": stage2_tile(
                self.net,
                shape.tokens,
                op._s1_tile,
                quant=args.fused_quant,
                gpus_per_node=shape.gpus_per_node,
            ),
            "input_rows": self.gather(tokens),
            "checks": [],
        }
        coalesce = fixture == "permuted"
        graph = None
        do_check = args.check
        baseline = args.shared_baseline if self.sh_n else "none"
        rep_op = None
        refresh = lambda: None  # re-derives baseline inputs after a routing change
        if self.sh_n:
            g = torch.Generator(device=device).manual_seed(args.seed + 31 + self.rank)
            self._sh_wts = (
                torch.rand((shape.tokens, self.sh_n), generator=g, device=device) + 0.5
            ).contiguous()
            res["shared"] = {"n": self.sh_n, "n_max": op.shared_n_max,
                             "baseline": baseline,
                             "mode": op._shared_mode() if baseline == "none" else None}
        try:
            call = lambda: self.fwd(
                op,
                shared.x[:tokens],
                shared.route_weights[:tokens],
                shared.topk_ids[:tokens],
            )
            if baseline == "fmoe":
                call, refresh = self.shared_fmoe_call(op, shape, shared, tokens)
            elif baseline == "replica":
                rep_op, call, refresh = self.shared_replica_op(op, shape, shared, tokens)

            def ref_forward(routed_only=False):
                out = reference.forward(coalesce_duplicates=coalesce)[:tokens].clone()
                if self.sh_n and not routed_only:
                    out = (out.float() + self.shared_term(
                        shape, shared.x[:tokens], args.fused_quant)).bfloat16()
                torch.cuda.synchronize(device)
                dist.barrier()
                return out

            checks = res["checks"]
            thr = args.rel_l2_threshold
            if do_check:
                self.log("[FUSED_CHECK] reference begin")
                expected = ref_forward()
                self.log("[FUSED_CHECK] reference done")
            eager_output = call()
            if not all(
                self.gather(tuple(eager_output.shape) == (tokens, shape.hidden))
            ):
                raise AssertionError(
                    "fused output shape did not follow actual input rows"
                )
            eager = eager_output.clone()
            torch.cuda.synchronize(device)
            if do_check:
                checks.append(self.rel_l2("eager_vs_mori", expected, eager, thr))
                if shared.placement is not None:
                    res["replica"] = self.replica_check(
                        op, shared, expected, eager, tokens, checks
                    )
                if self.sh_n and baseline == "none":
                    self.shared_checks(op, shape, shared, tokens, eager, checks,
                                       lambda: ref_forward(routed_only=True))
            graph, out = capture_graph(torch, dist, call, device)
            self.log("[FUSED_CHECK] graph captured")

            def replay_vs(label, ref, threshold):
                graph.replay()
                torch.cuda.synchronize(device)
                checks.append(self.rel_l2(label, ref, out[:tokens], threshold))

            if do_check:
                # Single replays alternate the generation parity, so a stage that
                # froze its parity at capture shows up as last generation's output.
                replay_vs("replay_vs_eager", eager, 1e-2)
                original = shared.x.clone()
                shared.x.mul_(-0.75)
                replay_vs("changed_input", ref_forward(), thr)
                shared.x.copy_(original)
                replay_vs("restored_input", eager, 1e-2)
                # Swapping the two expert nodes keeps each token's per-rank route
                # count; local-only routes become remote and stale payload must clear.
                # Invalid (-1) slots stay invalid: shifting them would route every
                # pad slot of every token to one expert (duplicate ids, overflow).
                original_ids = shared.topk_ids.clone()
                shared.topk_ids.copy_(
                    torch.where(
                        original_ids >= 0,
                        (original_ids + shape.experts // 2) % shape.experts,
                        original_ids,
                    )
                )
                refresh()
                replay_vs("swapped_routing", ref_forward(), thr)
                shared.topk_ids.copy_(original_ids)
                refresh()
                replay_vs("restored_routing", eager, 1e-2)
            ok = all(c["ok"] for c in checks)
            if do_check:
                self.out_hash("eager", eager)
            rs_n = int(os.environ.get("MEGAMOE_TEST_REPLAY_SAFETY", "0"))
            if ok and do_check and rs_n > 0 and baseline == "none":
                self.replay_safety(op, shared, graph, out, eager, tokens, rs_n, checks)
                ok = all(c["ok"] for c in checks)
            if ok:
                self.log("[FUSED_CHECK] initial checks passed; timing begin")
                self.time_path(res, graph, f"fused_t{shape.tokens}_{fixture}")
                self.log("[FUSED_CHECK] timing done")
                if do_check:
                    replay_vs("after_timing", eager, 1e-2)
                    if baseline == "none":
                        self.check_variable_rows(op, shared, res)
                    ok = all(c["ok"] for c in checks)
            res["ok"] = ok
            if self.rank == 0 and self.guard:
                res["config_problems"] = check_fused_config(
                    op.stage1_kernel_name,
                    res.get("kernel_names"),
                    args.comm_quant,
                    res["stage1_tile"],
                    res["stage2_tile"],
                )
        except RuntimeError as exc:
            exit_on_fatal_device_error(exc, self.rank)
            raise
        finally:
            graph = None  # free the graph before the operator's window
            torch.cuda.synchronize(device)
            dist.barrier()
            if rep_op is not None:
                rep_op.close()
            if not reuse_op:
                op.close()
        return res

    def shared_checks(self, op, shape, shared, tokens, eager, checks, routed_ref):
        """The same call as LOCAL_REPLICA input (bitwise), then N=0 on the same
        instance (routed reference) and back to N (bitwise)."""
        torch, dist, dev = self.torch, self.dist, self.device
        x, w, ids = (shared.x[:tokens], shared.route_weights[:tokens],
                     shared.topk_ids[:tokens])

        def bitwise(label, a, b):
            same = torch.tensor(int(torch.equal(a.view(torch.int16), b.view(torch.int16))),
                                dtype=torch.int64)
            dist.all_reduce(same, op=dist.ReduceOp.MIN)
            checks.append({"label": label, "rel_l2": float(1 - same.item()),
                           "threshold": 0.5, "ok": bool(same.item())})
            self.log(f"[SHARED] {label} bitwise={bool(same.item())}")

        rep_ids, rep_wts = self.replica_routing(shape, ids, w)
        got = op.forward(x, rep_wts, rep_ids, fused_shared_experts=self.sh_n).clone()
        torch.cuda.synchronize(dev)
        bitwise("shared_replica_input_vs_eager", got, eager)
        expected_routed = routed_ref()
        n0 = op.forward(x, w, ids).clone()
        torch.cuda.synchronize(dev)
        checks.append(self.rel_l2("shared_n0_vs_routed_ref", expected_routed, n0,
                                  self.args.rel_l2_threshold))
        back = self.fwd(op, x, w, ids).clone()
        torch.cuda.synchronize(dev)
        bitwise("shared_n_after_n0_vs_eager", back, eager)
        self.out_hash("shared_n0", n0)

    def shared_fmoe_call(self, op, shape, shared, tokens):
        """--shared-baseline fmoe: forward(N=0), then the N shared experts with
        aiter fused_moe on this rank's rows (MXFP8 x, INTERLEAVE w1), added."""
        import aiter
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant
        from aiter.ops.flydsl.moe_common import GateMode

        torch, n = self.torch, self.sh_n
        if self.args.fused_quant != "a8w4":
            raise ValueError("--shared-baseline fmoe is implemented for a8w4")
        sw = self.sh_weights

        def first_n(t):
            # Expert-major layouts: the first N of the bound N_MAX experts.
            return t[: t.shape[0] * n // self.sh_n_max]

        # The same tensors the a8w4 small-op hands fused_moe (MoriSmallOp).
        w1, w1s, w2, w2s = (first_n(t) for t in (sw.w1_gate_up, sw.w1_gate_up_scale,
                                                 sw.w2, sw.w2_scale))
        sh_ids = (torch.arange(n, dtype=torch.int32, device=self.device)
                  .expand(tokens, n).contiguous())
        act = {"swigluoai": aiter.ActivationType.Swiglu,
               "situv2": aiter.ActivationType.Situv2}.get(shape.activation,
                                                         aiter.ActivationType.Silu)
        sh_wts = self._sh_wts[:tokens]

        def call():
            routed = op.forward(shared.x[:tokens], shared.route_weights[:tokens],
                                shared.topk_ids[:tokens])
            if tokens == 0:
                return routed
            xq, xs = per_1x32_mx_quant(shared.x[:tokens], quant_mode="fp8")
            sh = fused_moe(
                xq, w1, w2, sh_wts, sh_ids, None, activation=act,
                quant_type=aiter.QuantType.per_1x32, doweight_stage1=False,
                w1_scale=w1s, w2_scale=w2s, a1_scale=xs, dtype=torch.bfloat16,
                swiglu_limit=float(self.net["swiglu_limit"]),
                gate_mode=GateMode.INTERLEAVE.value)
            return routed + sh

        return call, lambda: None

    def shared_replica_op(self, op, shape, shared, tokens):
        """--shared-baseline replica: an operator with topk+N and epr+N experts per
        rank (the shared experts' weights appended to each rank's routed ones),
        fed LOCAL_REPLICA ids; returns (operator, call, refresh)."""
        from aiter.ops.flydsl.kernels.mega_moe_internode import MegaMoEInternode

        torch, n, args = self.torch, self.sh_n, self.args
        w, sw = shared.prepared_weights, self.sh_weights
        h, k = shape.hidden, shape.inter
        per = (2 * k * h // 2, 2 * k * (h // 32), h * k // 2, h * (k // 32))
        cat = [
            torch.cat([a.view(torch.uint8).view(-1),
                       b.view(torch.uint8).view(-1)[: n * p]]).contiguous()
            for a, b, p in zip((w.w1, w.w1_scale, w.w2, w.w2_scale),
                               (sw.w1, sw.w1_scale, sw.w2, sw.w2_scale), per)
        ]
        rep_op = MegaMoEInternode(
            rank=self.rank, world_size=EP_SIZE, gpus_per_node=GPUS_PER_NODE,
            model_dim=h, inter_dim=k, experts=shape.experts + EP_SIZE * n,
            topk=shape.topk + n, quant=args.fused_quant, w1=cat[0], w1_scale=cat[1],
            w2=cat[2], w2_scale=cat[3], max_tok_per_rank=shape.tokens,
            swiglu_limit=self.net["swiglu_limit"], act=shape.activation,
            situ_beta=args.situ_beta, situ_linear_beta=args.situ_linear_beta,
            comm_quant=args.comm_quant, communicator=self.comm,
            max_recv_routes_per_rank=args.max_recv_routes_per_rank,
        )
        rep_ids, rep_wts = self.replica_routing(
            shape, shared.topk_ids[:tokens], shared.route_weights[:tokens])

        def refresh():
            i, ww = self.replica_routing(
                shape, shared.topk_ids[:tokens], shared.route_weights[:tokens])
            rep_ids.copy_(i)
            rep_wts.copy_(ww)

        call = lambda: rep_op.forward(shared.x[:tokens], rep_wts, rep_ids)
        return rep_op, call, refresh

    def replica_check(self, op, shared, expected, eager, tokens, checks):
        """--redundant: the same logical routing sent to every replica policy.

        Each output is checked against the logical reference (--rel-l2-threshold)
        and against the timed policy's output (``eager``): within 1e-2 (REPLICA_RTOL)
        unless the policy moves some (token, slot) to another node AND the node
        partials cross the rail in FP8 (comm_quant fp8 quantizes each node's partial
        sum, so regrouping slots across nodes changes the rounding; then only the
        reference threshold applies).  ``bitwise`` = identical on every rank.
        """
        torch, args = self.torch, self.args
        placement = shared.placement
        node_size = placement.ppr * GPUS_PER_NODE
        base_ids = shared.topk_ids.clone()
        base_node = torch.where(base_ids >= 0, base_ids.long() // node_size, -1)[:tokens]
        out = {}
        try:
            for policy in REPLICA_POLICIES:
                ids = placement.to_physical(
                    shared.logical_ids, policy, seed=args.seed + 7 + self.rank
                )
                shared.topk_ids.copy_(ids)
                got = op.forward(
                    shared.x[:tokens], shared.route_weights[:tokens], shared.topk_ids[:tokens]
                ).clone()
                torch.cuda.synchronize(self.device)
                node = torch.where(ids >= 0, ids.long() // node_size, -1)[:tokens]
                moved = torch.tensor(
                    [int((ids != base_ids)[:tokens].sum()), int((node != base_node).sum())],
                    dtype=torch.int64,
                )
                self.dist.all_reduce(moved)
                regrouped = bool(moved[1]) and args.comm_quant == "fp8"
                ref = self.rel_l2(f"replica_{policy}_vs_ref", expected, got,
                                  args.rel_l2_threshold)
                pair = self.rel_l2(
                    f"replica_{policy}_vs_{args.replica_select}",
                    eager,
                    got,
                    args.rel_l2_threshold if regrouped else REPLICA_RTOL,
                )
                same = torch.tensor(
                    int(torch.equal(got.view(torch.int16), eager.view(torch.int16))),
                    dtype=torch.int64,
                )
                self.dist.all_reduce(same, op=self.dist.ReduceOp.MIN)
                checks += [ref, pair]
                out[policy] = {
                    "rel_l2_ref": ref["rel_l2"],
                    "rel_l2_vs_timed": pair["rel_l2"],
                    "pair_threshold": pair["threshold"],
                    "bitwise_vs_timed": bool(same.item()),
                    "slots_moved": int(moved[0]),
                    "slots_changed_node": int(moved[1]),
                }
                self.log(
                    f"[REPLICA] {policy:<9} vs_ref={ref['rel_l2']:.4g} "
                    f"vs_{args.replica_select}={pair['rel_l2']:.3g} "
                    f"bitwise={bool(same.item())} slots_moved={int(moved[0])} "
                    f"changed_node={int(moved[1])} "
                    f"{'PASS' if ref['ok'] and pair['ok'] else 'FAIL'}"
                )
        finally:
            shared.topk_ids.copy_(base_ids)
        return out

    def out_hash(self, label, tensor):
        """MEGAMOE_TEST_OUT_HASH=1: md5 over every rank's output bytes, so two
        processes (e.g. two kernel variants on the same seed) compare bitwise."""
        if os.environ.get("MEGAMOE_TEST_OUT_HASH", "0") == "0":
            return
        import hashlib

        data = tensor.detach().contiguous().view(-1).view(self.torch.uint8).cpu().numpy()
        rows = self.gather(hashlib.md5(data.tobytes()).hexdigest())
        self.log(f"[OUT_HASH] {label} {hashlib.md5(''.join(rows).encode()).hexdigest()}")

    def replay_safety(self, op, shared, graph, out, eager, tokens, n, checks):
        """MEGAMOE_TEST_REPLAY_SAFETY=n: graph-replay stress on the same operator
        buffers, every checked replay compared bitwise with an eager output on
        the GPU (no host sync inside a run).

        Checked replays alternate two input states, (x, ids) and (-0.75 x,
        expert nodes swapped), and the output is poisoned before each, so a
        replay that accepts last replay's payload, routing or ready flags, or
        skips writing, does not match.

        a        n replays of one graph
        a_burst  n replays with nothing in between (fixed inputs); the output is
                 poisoned before the last one, which is compared
        b        graphs of mtpr*3/4, mtpr and mtpr/2 rows, replayed in turn
        c        as a, with a bf16 GEMM on a second stream during every replay
        """
        torch, dist, dev = self.torch, self.dist, self.device
        x, wts, ids = shared.x, shared.route_weights, shared.topk_ids
        x0, ids0 = x.clone(), ids.clone()
        n_exp = int(op.experts)
        states = [
            (x0, ids0),
            (x0 * -0.75, torch.where(ids0 >= 0, (ids0 + n_exp // 2) % n_exp, ids0)),
        ]

        def set_state(k):
            x.copy_(states[k][0])
            ids.copy_(states[k][1])

        def eager_of(rows, k):
            set_state(k)
            e = self.fwd(op, x[:rows], wts[:rows], ids[:rows]).clone()
            torch.cuda.synchronize(dev)
            self.out_hash(f"eager_rows{rows}_s{k}", e)
            return e

        def run(label, plan, count, hog=None, burst=False):
            # plan(i) -> (graph, output view, expected, state or None)
            bad = torch.zeros(count, dtype=torch.int64, device=dev)
            torch.cuda.synchronize(dev)
            dist.barrier()
            t0 = time.time()
            for i in range(count):
                g, o, e, k = plan(i)
                checked = not burst or i == count - 1
                if checked:
                    if k is not None:
                        set_state(k)
                    o.fill_(7.0)
                if hog is not None:
                    hog()
                g.replay()
                if checked:
                    diff = o.view(torch.int16) != e.view(torch.int16)
                    bad[i : i + 1].copy_(diff.sum().view(1))
            torch.cuda.synchronize(dev)
            secs = time.time() - t0
            per = bad.cpu().tolist()
            bad_replays = sum(1 for v in per if v)
            first = next((i for i, v in enumerate(per) if v), -1)
            rows = self.gather((bad_replays, first, max(per)))
            total_bad = sum(r[0] for r in rows)
            self.log(
                f"[REPLAY_SAFETY] {label} replays={count} bad_replays_all_ranks={total_bad} "
                f"first_bad_per_rank={[r[1] for r in rows]} max_bad_elems={max(r[2] for r in rows)} "
                f"secs={secs:.1f}"
            )
            checks.append(
                {"label": f"rs_{label}", "rel_l2": float(total_bad), "threshold": 0.5,
                 "ok": total_bad == 0}
            )

        self.log(f"[REPLAY_SAFETY] begin n={n} tokens={tokens} mtpr={op.mtpr}")
        exp = [eager_of(tokens, 0), eager_of(tokens, 1)]
        base_out = out[:tokens]
        run("a", lambda i: (graph, base_out, exp[i % 2], i % 2), n)
        set_state(0)
        run("a_burst", lambda i: (graph, base_out, exp[0], None), n, burst=True)

        variants = []
        for rows in (op.mtpr * 3 // 4, op.mtpr, op.mtpr // 2):
            e = [eager_of(rows, 0), eager_of(rows, 1)]
            set_state(0)
            call = lambda r=rows: self.fwd(op, x[:r], wts[:r], ids[:r])
            g, o = capture_graph(torch, dist, call, dev)
            variants.append((g, o, e))
        # Row count cycles with period 3, input state with period 2.
        run("b", lambda i: (variants[i % 3][0], variants[i % 3][1],
                            variants[i % 3][2][i % 2], i % 2), n)
        variants = None

        side = torch.cuda.Stream(device=dev)
        gen = torch.Generator(device=dev).manual_seed(7)
        ha = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16, generator=gen)
        hb = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16, generator=gen)
        hc = torch.empty_like(ha)

        def hog():
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                torch.mm(ha, hb, out=hc)

        run("c", lambda i: (graph, base_out, exp[i % 2], i % 2), n, hog=hog)
        side.synchronize()
        del ha, hb, hc
        set_state(0)
        torch.cuda.synchronize(dev)

    def check_variable_rows(self, op, shared, res):
        """Compare unequal rank-local lengths to explicitly padded input."""
        torch, dist = self.torch, self.dist
        lengths = (0, 1, op.mtpr // 2, max(0, op.mtpr - 1), op.mtpr)
        tokens = lengths[self.rank % len(lengths)]
        x = torch.zeros_like(shared.x)
        ids = torch.full_like(shared.topk_ids, -1)
        weights = torch.zeros_like(shared.route_weights)
        x[:tokens].copy_(shared.x[:tokens])
        ids[:tokens].copy_(shared.topk_ids[:tokens])
        weights[:tokens].copy_(shared.route_weights[:tokens])
        expected = self.fwd(op, x, weights, ids, slice_output=False).clone()
        actual = self.fwd(
            op, x[:tokens], weights[:tokens], ids[:tokens], slice_output=False
        )
        torch.cuda.synchronize(self.device)
        res["checks"].append(
            self.rel_l2("variable_rows_full_output", expected, actual, 1e-2)
        )
        res["rank_input_rows"] = self.gather(tokens)
        q, scales = op.quantize(x[:tokens])
        for label, call in (
            (
                "variable_rows",
                lambda: self.fwd(op, x[:tokens], weights[:tokens], ids[:tokens]),
            ),
            (
                "variable_rows_prequant",
                lambda: self.fwd_prequant(op, q, scales, weights[:tokens], ids[:tokens]),
            ),
        ):
            graph, out = capture_graph(torch, dist, call, self.device)
            shapes_ok = self.gather(tuple(out.shape) == (tokens, op.model_dim))
            if not all(shapes_ok):
                raise AssertionError(f"{label}: output shape did not follow input rows")
            for replay in range(2):
                graph.replay()
                torch.cuda.synchronize(self.device)
                res["checks"].append(
                    self.rel_l2(f"{label}_replay{replay}", expected[:tokens], out, 1e-2)
                )
            del graph

        # Every rank may be empty simultaneously. Poison the complete output
        # before replay so an empty return cannot hide unwritten capacity rows.
        zeros = torch.zeros_like(expected)
        empty_x, empty_weights, empty_ids = x[:0], weights[:0], ids[:0]
        empty_q, empty_scales = op.quantize(empty_x)
        for label, call in (
            (
                "all_empty_rows",
                lambda: self.fwd(
                    op, empty_x, empty_weights, empty_ids, slice_output=False
                ),
            ),
            (
                "all_empty_rows_prequant",
                lambda: self.fwd_prequant(
                    op,
                    empty_q,
                    empty_scales,
                    empty_weights,
                    empty_ids,
                    slice_output=False,
                ),
            ),
        ):
            graph, out = capture_graph(torch, dist, call, self.device)
            for replay in range(2):
                out.fill_(7.0)
                graph.replay()
                torch.cuda.synchronize(self.device)
                res["checks"].append(
                    self.rel_l2(f"{label}_replay{replay}", zeros, out, 1e-2)
                )
            del graph

    def run_smallop(self, shape, path, fixture):
        res = {
            "quant": path.quant,
            "mori_kernel": path.mori_kernel,
            "mori_config": path.mori_config,
        }
        if self.args.timing:
            graph, _ = capture_graph(self.torch, self.dist, path.forward, self.device)
            self.time_path(
                res, graph, f"smallop_t{shape.tokens}_{fixture}", profile=False
            )
            del graph
        else:  # still look the config up in the fused_moe tune table
            path.forward()
            self.torch.cuda.synchronize(self.device)
        q_a = (
            "torch.float8_e4m3fn" if path.quant == "a8w4" else "torch.float4_e2m1fn_x2"
        )
        tune = self.gather(self.tune_log.take(q_a))
        res["tune"] = {
            "hits": sum(t["hits"] for t in tune),
            "misses": sum(t["misses"] for t in tune),
            "example": tune[0]["example"],
        }
        res["ok"] = bool(res["tune"]["misses"] == 0 or self.args.allow_tune_miss)
        return res

    def time_path(self, res, graph, case, profile=True):
        args = self.args
        if "total" in args.timing:
            self.log(f"[TIMING] {case} GPU events begin")
            samples = time_replays(
                self.torch, self.dist, graph, self.device, args.warmup, args.iters
            )
            res["total"] = gpu_stats(self.gather(samples))
            self.log(f"[TIMING] {case} GPU events done")
        if profile and "breakdown" in args.timing:
            if "total" not in args.timing:
                for _ in range(args.warmup):
                    graph.replay()
                self.torch.cuda.synchronize(self.device)
            self.dist.barrier()
            trace = self.out_root / f"{case}_rank{self.rank}.json"
            self.log(f"[TIMING] {case} profiler begin")
            rows, names = profile_breakdown(
                self.torch,
                self.dist,
                graph,
                self.device,
                args.prof_replays,
                args.prof_tail,
                trace,
            )
            gathered = self.gather(rows)
            self.log(f"[TIMING] {case} profiler done")
            if all(gathered):
                keys = set.intersection(*(set(r) for r in gathered))
                res["breakdown"] = {
                    k: statistics.mean(r[k] for r in gathered) for k in keys
                }
                res["breakdown_ranks"] = gathered
                res["kernel_names"] = names
            else:
                res["breakdown_error"] = (
                    names if rows is None else "missing on some ranks"
                )

    def run(self):
        failed = False
        for tpr in self.args.tprs:
            for fixture in self.args.fixtures:
                rec = self.run_case(tpr, fixture)
                rec["compare"] = compare(rec)
                self.results.append(rec)
                if self.rank == 0:
                    failed |= print_case(self.net, self.args, rec)
                    self.write_results()  # every case, so a later hang keeps it
        if self.rank == 0:
            print_summary(self.args, self.results)
            print(f"[RESULTS] {self.write_results()}", flush=True)
        # Every node's launcher must stop the same regression queue on failure.
        # Only rank zero prints/grades the case, so share its final status before
        # ranks close the process group and independent launchers advance.
        status = [failed if self.rank == 0 else None]
        self.dist.broadcast_object_list(status, src=0)
        return bool(status[0])

    def write_results(self):
        out = self.out_root / "results.json"
        out.write_text(
            json.dumps(
                {
                    "args": {
                        k: sorted(v) if isinstance(v, set) else v
                        for k, v in vars(self.args).items()
                    },
                    "network": self.net,
                    "results": self.results,
                },
                indent=2,
            )
            + "\n"
        )
        return out

    def close(self):
        self.dist.barrier()
        self.torch.cuda.synchronize(self.device)
        for path in self._smallop_paths:
            path.close()
        self._smallop_paths.clear()
        op = getattr(self, "_route_fused_op", None)
        if op is not None:
            op.close()
            self._route_fused_op = None
        if self.comm is not None:
            self.comm.destroy()
        self.dist.destroy_process_group()


# --------------------------------------------------------------------------
# Report (rank 0)
# --------------------------------------------------------------------------


def fmt(value):
    return "-" if value is None else f"{value:.1f}"


def compare(rec):
    """Small-op / fused ratios for both complete-forward timing estimators."""
    fused, small = rec.get("fused") or {}, rec.get("smallop") or {}
    ft, st = fused.get("total") or {}, small.get("total") or {}
    fmin, smin = ft.get("min"), st.get("min")
    fmean, smean = ft.get("mean"), st.get("mean")
    return {
        "speedup": smin / fmin if fmin and smin else None,
        "mean_speedup": smean / fmean if fmean and smean else None,
    }


def fmt_x(value):
    return "-" if value is None else f"{value:.2f}x"


def print_case(net, args, rec):
    fused, small = rec.get("fused"), rec.get("smallop")
    p = lambda msg: print(msg, flush=True)
    p(f"[CASE] TPR={rec['tpr']} fixture={rec['fixture']}")
    load = rec.get("receive_load")
    if load:
        p(
            f"  receive   routes/rank={load['routes_per_rank']} "
            f"max/mean={load['max_mean']:.3f}"
        )
    el = rec.get("expert_load")
    if el:
        span = lambda v: f"{min(v)}..{max(v)} (mean {sum(v) / len(v):.1f})"
        p(
            f"  experts   with rows/rank {span(el['active_experts'])}  32-row tiles/rank "
            f"{span(el['tiles32'])}  max rows of one expert {max(el['max_expert_rows'])}"
        )
    red = rec.get("redundant")
    if red:
        p(
            f"  redundant placement={red['kind']} R={red['redundant_per_rank']} "
            f"physical={red['physical']} ({red['experts_per_rank']}/rank) "
            f"copies={red['copies_histogram']} select={red['replica_select']} | "
            f"logical routes/rank={red['logical_routes_per_rank']} "
            f"max/mean={red['logical_max_mean']:.3f}"
        )
    failed = False
    if fused:
        t1, t2 = fused["stage1_tile"], fused["stage2_tile"]
        p(
            f"  tile      stage1 G={t1['tile_group']} (BM={32 * t1['tile_group']}) "
            f"split_local={t1['split_local']} fanout_ctas_per_dest={t1['fanout_ctas_per_dest']} [{t1['source']}]"
            f" | stage2 BM={t2['gemm2_bm']} BN={t2['gemm2_bn']} grid={t2['grid']} [{t2['source']}]"
            f" intra={t2.get('intra_comm', '-')} [{t2.get('comm_source', '-')}]"
        )
        p(
            f"  derived   pad_skip={int(t2.get('pad_skip', 0))} g2_tail={int(t2.get('g2_tail', 0))}"
            f" w2_nt={int(t2.get('w2_nt', 0))} a_look={t2.get('a_look', '-')}"
            f" p1dyn={t2.get('p1dyn', '-')} dispatch_chunks={t2.get('dispatch_chunks', '-')}"
        )
        p(f"  kernel    {fused['stage1_kernel']}")
        if fused["checks"]:
            state = "PASS" if all(c["ok"] for c in fused["checks"]) else "FAIL"
            p(
                f"  check     {state} "
                + "  ".join(
                    f"{c['label']}={c['rel_l2']:.4g}"
                    + ("" if c["ok"] else f"(>={c['threshold']})")
                    for c in fused["checks"]
                )
            )
        for problem in fused.get("config_problems", []):
            p(f"  GUARD FAIL {problem}")
        failed |= not fused["ok"] or bool(fused.get("config_problems"))
    ft = (fused or {}).get("total")
    st = (small or {}).get("total")
    if ft or st:
        speed = (
            f"  speedup min/mean {fmt_x(rec['compare']['speedup'])} / "
            f"{fmt_x(rec['compare']['mean_speedup'])}"
            if ft and st
            else ""
        )
        p(
            f"  GPU total (us, full forward including quant and communication; "
            f"last {min(20, args.iters)} replays; "
            f"min=global min, mean=mean(rank mean))  "
            f"fused {fmt((ft or {}).get('min'))} / {fmt((ft or {}).get('mean'))}"
            f"  | small-op {fmt((st or {}).get('min'))} / {fmt((st or {}).get('mean'))}{speed}"
        )
        p(
            f"  GPU max-rank (us, last {min(20, args.iters)} replays; "
            f"maximum across ranks at each replay; p50 / p90)  "
            f"fused {fmt((ft or {}).get('max_rank_p50'))} / "
            f"{fmt((ft or {}).get('max_rank_p90'))} | small-op "
            f"{fmt((st or {}).get('max_rank_p50'))} / "
            f"{fmt((st or {}).get('max_rank_p90'))}"
        )
    fb = (fused or {}).get("breakdown")
    if fused and fused.get("breakdown_error"):
        p(f"  breakdown fused unavailable: {fused['breakdown_error']}")
    if fb:
        p(
            f"  breakdown (us, GPU kernels; same minimum-kernel-sum replay per rank "
            f"from {args.prof_replays - args.prof_tail}..{args.prof_replays - 1}, "
            f"mean over ranks; profiling separate from GPU total)"
        )
        for label, key in (
            ("quant", "quant"),
            ("stage1", "stage1"),
            ("stage2", "stage2"),
            ("quant+s1+s2", "device_total"),
            ("one kernel", "one"),
            ("replay span", "span"),
        ):
            if key in fb:
                p(f"    {label:<12} {fmt(fb[key]):>8}")
    if small:
        t = small["tune"]
        # Cached metadata emits no lookup log, which alone cannot prove a hit.
        state = "MISS" if t["misses"] else "HIT" if t["hits"] else "NO LOOKUP LOG"
        p(
            f"  small-op  {small['quant']} fused_moe tune {state} (hits={t['hits']} "
            f"misses={t['misses']}) csv={os.environ.get('AITER_CONFIG_FMOE')}"
        )
        if state == "MISS":
            p(f"    {t['example']}")
        failed |= not small["ok"]
    return failed


def print_summary(args, results):
    print(
        f"[SUMMARY] network={args.network} (us; GPU totals include quantization and "
        f"communication; last {min(20, args.iters)} replays; "
        f"min=global min, mean=mean(rank mean); "
        f"speedup = SmallOp GPU / Mega GPU for each estimator; "
        f"quant/stage1/stage2/sum come from separate profiling)",
        flush=True,
    )
    print(
        f"  {'TPR':>5} {'fixture':<9} {'check':<5} {'relL2':>8} "
        f"{'quant':>9} {'stage1':>9} {'stage2':>9} {'q+s1+s2':>9} "
        f"{'Mega min':>9} {'Small min':>11} {'min speed':>9} "
        f"{'Mega mean':>11} {'Small mean':>12} {'mean speed':>10} "
        f"{'Mega max50':>10} {'Mega max90':>10} "
        f"{'Small max50':>11} {'Small max90':>11} {'load max/mean':>13}",
        flush=True,
    )
    for rec in results:
        fused, small = rec.get("fused") or {}, rec.get("smallop") or {}
        checks = fused.get("checks") or []
        state = (
            "-"
            if not checks
            else (
                "PASS"
                if all(c["ok"] for c in checks) and not fused.get("config_problems")
                else "FAIL"
            )
        )
        rel = next((c["rel_l2"] for c in checks if c["label"] == "eager_vs_mori"), None)
        ft, st = (fused.get("total") or {}).get("min"), (small.get("total") or {}).get(
            "min"
        )
        fb = fused.get("breakdown") or {}
        mt, stotal = fused.get("total") or {}, small.get("total") or {}
        print(
            f"  {rec['tpr']:>5} {rec['fixture']:<9} {state:<5} "
            f"{'-' if rel is None else f'{rel:.5f}':>8} "
            f"{fmt(fb.get('quant')):>9} {fmt(fb.get('stage1')):>9} "
            f"{fmt(fb.get('stage2')):>9} {fmt(fb.get('device_total')):>9} "
            f"{fmt(ft):>9} {fmt(st):>11} {fmt_x(rec['compare']['speedup']):>9} "
            f"{fmt(mt.get('mean')):>11} {fmt(stotal.get('mean')):>12} "
            f"{fmt_x(rec['compare']['mean_speedup']):>10} "
            f"{fmt(mt.get('max_rank_p50')):>10} {fmt(mt.get('max_rank_p90')):>10} "
            f"{fmt(stotal.get('max_rank_p50')):>11} {fmt(stotal.get('max_rank_p90')):>11} "
            f"{fmt((rec.get('receive_load') or {}).get('max_mean')):>13}",
            flush=True,
        )


def exit_on_fatal_device_error(exc, rank):
    """A poisoned GPU context cannot execute the cleanup collective.

    Exit this worker without unwinding GPU/CCO resources. The owning process
    releases them; torchrun receives a real failure instead of waiting for the
    launcher's timeout. Ordinary numerical or host errors still clean up.
    """
    fatal = (
        "device-side assert",
        "device side assert",
        "illegal memory access",
        "unspecified launch failure",
        "hipErrorAssert",
        "hipErrorIllegalAddress",
        "hipErrorLaunchFailure",
    )
    if any(message in str(exc) for message in fatal):
        print(f"[FATAL_GPU_ERROR] rank={rank}: {exc}", flush=True)
        sys.stderr.flush()
        os._exit(1)


def main(argv=None):
    args = parse_args(argv)
    net = resolve_network(args)
    apply_env(args, net)
    runner = Runner(args, net)
    runner.log(
        f"[CONFIG] network={args.network} shape={net} tpr={args.tprs} "
        f"fixtures={args.fixtures} paths={sorted(args.paths)} "
        f"timing={sorted(args.timing) or 'none'} check={args.check} "
        f"comm_quant={args.comm_quant} set={args.env_set} "
        f"redundant={args.redundant} replica_select={args.replica_select}"
    )
    try:
        failed = runner.run()
    except RuntimeError as exc:
        exit_on_fatal_device_error(exc, runner.rank)
        raise
    finally:
        runner.close()
    return 1 if failed else 0


# --------------------------------------------------------------------------
# Launcher: plain python3 entry, one torchrun job per network
# --------------------------------------------------------------------------

# Transport environment of the two-node ionic setup; a value already exported
# by the caller wins for the setdefault ones.
LAUNCH_ENV_DEFAULT = {
    "MORI_DEVICE_NIC": "ionic",
    "MORI_RDMA_DEVICES": "^rocep193s0f0,rocep193s0f1",
    "MORI_IB_GID_INDEX": "1",
    "MORI_SHMEM_HEAP_SIZE": "40G",
    # SDMA queues for the fused stage2 at max_tok_per_rank >= 2048; without
    # them the operator keeps the xGMI push.
    "MORI_ENABLE_SDMA": "1",
}
LAUNCH_ENV_FORCED = {
    "OMP_NUM_THREADS": "1",
    "MORI_NUM_QP_PER_PE": "2",
    "MORI_EP_LAUNCH_CONFIG_MODE": "AUTO",
    "AITER_MOE_EXPERT_BALANCE": "true",
    "AMD_SERIALIZE_KERNEL": "0",
    "FLYDSL_RUNTIME_ENABLE_CACHE": "1",
}


def _run_job(cmd, env, log, timeout):
    """Run one torchrun job, copying its output to stdout and ``log``.

    On timeout the whole process group gets SIGTERM, then SIGKILL 30 s later.
    """
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    expired = threading.Event()

    def kill():
        expired.set()
        for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, None)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            if wait is None:
                return
            try:
                proc.wait(wait)
                return
            except subprocess.TimeoutExpired:
                pass

    timer = threading.Timer(timeout, kill)
    timer.start()
    try:
        for line in proc.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        rc = proc.wait()
    finally:
        timer.cancel()
    if expired.is_set():
        msg = f"[LAUNCH] timeout after {timeout}s, rc={rc}\n".encode()
        sys.stdout.buffer.write(msg)
        log.write(msg)
        rc = rc or 124
    return rc


def launch(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.node_rank is None or not args.master_addr:
        raise SystemExit(
            "launcher needs --node-rank and --master-addr "
            "(or start the script under torchrun yourself)"
        )
    out_root = REPO_ROOT / args.out_dir / args.tag  # the jobs run in REPO_ROOT
    status = out_root / f"node{args.node_rank}.status"
    if status.exists():
        raise SystemExit(f"run tag already exists: {status}")
    out_root.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    for key, value in LAUNCH_ENV_DEFAULT.items():
        env.setdefault(key, value)
    env.update(LAUNCH_ENV_FORCED)
    for key in ("GLOO_SOCKET_IFNAME", "MORI_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
        env[key] = args.socket_ifname
    env["PYTHONPATH"] = os.pathsep.join(
        v for v in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if v
    )

    multi = len(args.networks) > 1
    rcs = {}
    with open(out_root / f"node{args.node_rank}.log", "wb") as log:
        for i, network in enumerate(args.networks):
            tag = f"{args.tag}/{network}" if multi else args.tag
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "torch.distributed.run",
                f"--nnodes={args.nnodes}",
                f"--nproc-per-node={GPUS_PER_NODE}",
                f"--node-rank={args.node_rank}",
                f"--master-addr={args.master_addr}",
                f"--master-port={args.master_port + i}",
                "--max-restarts=0",
            ]
            if args.torchrun_wrap:
                cmd += ["--no-python", args.torchrun_wrap]
            cmd += [
                os.path.abspath(__file__),
                *argv,
                "--network",
                network,
                "--tag",
                tag,
            ]
            head = (
                f"[LAUNCH] {time.strftime('%T')} network={network} ({i + 1}/"
                f"{len(args.networks)}) node_rank={args.node_rank} "
                f"port={args.master_port + i} tag={tag}\n"
            ).encode()
            sys.stdout.buffer.write(head)
            sys.stdout.flush()
            log.write(head)
            rcs[network] = _run_job(cmd, env, log, args.timeout)
        tail = (
            f"[LAUNCH] {time.strftime('%T')} done "
            + " ".join(f"{n}={rc}" for n, rc in rcs.items())
            + "\n"
        ).encode()
        sys.stdout.buffer.write(tail)
        log.write(tail)
    rc = next((rc for rc in rcs.values() if rc), 0)
    status.write_text(f"{rc}\n")
    return rc


if __name__ == "__main__":
    sys.exit(main() if "RANK" in os.environ else launch())
