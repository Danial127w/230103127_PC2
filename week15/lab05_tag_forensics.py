
"""Lab 2.1 — Wildcard Tag Collision & Message Matching."""

import time
from mpi4py import MPI
from common import machine_seed

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

if size != 5:
    if rank == 0:
        print("Run with -np 5")
    raise SystemExit(1)

S = machine_seed()
trials = 20

if rank == 0:
    bad = 0

    for trial in range(trials):
        seen = {}

        for _ in range(8):
            status = MPI.Status()

            val = comm.recv(
                source=MPI.ANY_SOURCE,
                tag=MPI.ANY_TAG,
                status=status
            )

            src = status.Get_source()
            tag = status.Get_tag()

            if tag == 2 and (src, 1) not in seen:
                bad += 1

            seen[(src, tag)] = val

    print(
        f"Out-of-order observations: "
        f"{bad} across {trials} trials"
    )

else:
    for trial in range(trials):
        time.sleep(((S + rank * trial) % 7) * 0.0002)

        comm.send(
            S + rank * 100 + 1,
            dest=0,
            tag=1
        )

        time.sleep(((S + rank + trial * 3) % 5) * 0.0002)

        comm.send(
            S + rank * 100 + 2,
            dest=0,
            tag=2
        )

comm.Barrier()

# Corrected communication with explicit phase tags.

if rank == 0:
    corrected = {}

    for phase in (11, 12):
        for _ in range(4):
            status = MPI.Status()

            comm.Probe(
                source=MPI.ANY_SOURCE,
                tag=phase,
                status=status
            )

            src = status.Get_source()

            corrected[(src, phase)] = comm.recv(
                source=src,
                tag=phase
            )

    print("Corrected reconstruction:", corrected)

else:
    comm.send(
        S + rank * 100 + 1,
        dest=0,
        tag=11
    )

    comm.send(
        S + rank * 100 + 2,
        dest=0,
        tag=12
    )
