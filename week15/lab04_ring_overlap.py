
"""Lab 1.4 — Non-Blocking Ring Shift with Latency Hiding."""

import numpy as np
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if size != 8:
    if rank == 0:
        print("Run with -np 8")
    raise SystemExit(1)

S = machine_seed()

initial = np.full(
    2_000_000,
    (S % 97) + rank * 0.5,
    dtype=np.float64
)

current = initial.copy()

local = np.random.default_rng(S + rank).random((700, 700))
v = np.random.default_rng(S + rank + 1).random(700)

comm.Barrier()
t0 = MPI.Wtime()

for hop in range(size):
    recv = np.empty_like(current)

    reqs = [
        comm.Irecv(
            recv,
            source=(rank - 1) % size,
            tag=hop
        ),
        comm.Isend(
            current,
            dest=(rank + 1) % size,
            tag=hop
        )
    ]

    _ = local @ v

    MPI.Request.Waitall(reqs)
    current = recv

overlap_time = MPI.Wtime() - t0

assert np.allclose(current, initial, rtol=0, atol=0)

current = initial.copy()

comm.Barrier()
t1 = MPI.Wtime()

for hop in range(size):
    recv = np.empty_like(current)

    comm.Sendrecv(
        current,
        dest=(rank + 1) % size,
        sendtag=100 + hop,
        recvbuf=recv,
        source=(rank - 1) % size,
        recvtag=100 + hop
    )

    _ = local @ v
    current = recv

serial_time = MPI.Wtime() - t1

assert np.allclose(current, initial, rtol=0, atol=0)

print(
    f"Rank {rank}: overlap={overlap_time:.4f}s "
    f"serialized={serial_time:.4f}s",
    flush=True
)
