
"""Lab 3.3 — 2D Halo Exchange with Cartesian Topology."""

import numpy as np
from mpi4py import MPI
from common import machine_seed

world = MPI.COMM_WORLD
rank, size = world.Get_rank(), world.Get_size()

if size not in (6, 9):
    if rank == 0:
        print("Run with -np 6 or -np 9")
    raise SystemExit(1)

dims = MPI.Compute_dims(size, 2)

cart = world.Create_cart(
    dims,
    periods=[True, True],
    reorder=True
)

cr = cart.Get_rank()
S = machine_seed()

u = np.full(
    (66, 66),
    (S % 50) + cr * 3.14,
    dtype=np.float64
)

u[1:-1, 1:-1] = (S % 50) + cr * 3.14

north, south = cart.Shift(0, 1)
west, east = cart.Shift(1, 1)


def exchange():
    cart.Sendrecv(
        u[1, 1:-1].copy(),
        dest=north,
        sendtag=1,
        recvbuf=u[-1, 1:-1],
        source=south,
        recvtag=1
    )

    cart.Sendrecv(
        u[-2, 1:-1].copy(),
        dest=south,
        sendtag=2,
        recvbuf=u[0, 1:-1],
        source=north,
        recvtag=2
    )

    cart.Sendrecv(
        u[1:-1, 1].copy(),
        dest=west,
        sendtag=3,
        recvbuf=u[1:-1, -1],
        source=east,
        recvtag=3
    )

    cart.Sendrecv(
        u[1:-1, -2].copy(),
        dest=east,
        sendtag=4,
        recvbuf=u[1:-1, 0],
        source=west,
        recvtag=4
    )


def global_sum():
    return world.allreduce(
        float(u[1:-1, 1:-1].sum()),
        op=MPI.SUM
    )


initial = global_sum()

for it in range(1, 251):
    exchange()

    old = u.copy()

    u[1:-1, 1:-1] = 0.2 * (
        old[1:-1, 1:-1]
        + old[:-2, 1:-1]
        + old[2:, 1:-1]
        + old[1:-1, :-2]
        + old[1:-1, 2:]
    )

    if it in (125, 250):
        current = global_sum()

        if rank == 0:
            print(
                f"Step {it}: "
                f"global sum={current:.12f}, "
                f"drift={current-initial:.3e}"
            )

if rank == 0:
    print("Initial global sum:", initial)
    print("Cartesian dimensions:", dims)
