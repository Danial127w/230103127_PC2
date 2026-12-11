
"""Lab 2.3 — Collective Divergence & Conditional Barrier Deadlock."""

import numpy as np
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if size != 4:
    if rank == 0:
        print("Run with -np 4")
    raise SystemExit(1)

S = machine_seed()

# Demonstrate different local stopping iterations.

local_exit = None

for it in range(1, 500):
    res = abs(np.sin(S + rank * it))

    if res < 0.05:
        local_exit = it
        break

all_exits = comm.gather(local_exit, root=0)

if rank == 0:
    print("Local exit iterations:", all_exits)
    print("First local exit:", min(all_exits))

# Corrected synchronized termination.

global_res = float("inf")

for it in range(1, 500):
    res = abs(np.sin(S + rank * it))

    global_res = comm.allreduce(
        res,
        op=MPI.MAX
    )

    if global_res < 0.05:
        break

if rank == 0:
    print(
        f"Synchronized termination: "
        f"iteration={it}, "
        f"global residual={global_res:.12g}"
    )
