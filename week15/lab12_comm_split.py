
"""Lab 4.2 — Communicator Splitting & Hierarchical Aggregation."""

import numpy as np
from mpi4py import MPI
from common import machine_seed

world = MPI.COMM_WORLD
rank, size = world.Get_rank(), world.Get_size()

if size != 8:
    if rank == 0:
        print("Run with -np 8")
    raise SystemExit(1)

S = machine_seed()

color = rank % 2

sub = world.Split(
    color,
    key=rank
)

sub_rank = sub.Get_rank()

shm = world.Split_type(
    MPI.COMM_TYPE_SHARED,
    key=rank
)

shm_rank = shm.Get_rank()

vec = np.random.default_rng(
    S + rank
).random(500)

prefix = np.empty_like(vec)

sub.Exscan(
    vec,
    prefix,
    op=MPI.SUM
)

if sub_rank == 0:
    prefix.fill(0)

group_total = sub.allreduce(
    float(vec.sum()),
    op=MPI.SUM
)

remote_leader = 1 - color

inter = sub.Create_intercomm(
    0,
    world,
    remote_leader,
    tag=77
)

contribution = (
    group_total if sub_rank == 0 else 0.0
)

other_group_total = inter.allreduce(
    contribution,
    op=MPI.SUM
)

combined_checksum = (
    group_total + other_group_total
)

rows = world.gather(
    (
        rank,
        color,
        sub_rank,
        shm_rank,
        combined_checksum if sub_rank == 0 else None
    ),
    root=0
)

if rank == 0:
    print(
        "world_rank color sub_rank "
        "shm_rank combined_checksum"
    )

    for row in sorted(rows):
        print(*row)

inter.Free()
shm.Free()
sub.Free()
