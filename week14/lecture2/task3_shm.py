
import ctypes
import hashlib
import multiprocessing as mp
from multiprocessing import shared_memory
import time

from lab_common import log_trial

SIZE = 100_000
STEPS = 500
PS = (1, 2, 4, 8)
TRIALS = 2


def copy_to_shared_memory(shm, data):
    """Copy data into the beginning of a SharedMemory buffer."""
    if len(data) > len(shm.buf):
        raise ValueError(
            f"Data size {len(data)} exceeds buffer size {len(shm.buf)}"
        )

    destination = ctypes.addressof(
        ctypes.c_char.from_buffer(shm.buf)
    )

    ctypes.memmove(destination, data, len(data))


def shm_worker(name_a, name_b, size, steps,
               start, stop, barrier, active):

    shm_a = shared_memory.SharedMemory(name=name_a)
    shm_b = shared_memory.SharedMemory(name=name_b)

    try:
        a = shm_a.buf
        b = shm_b.buf

        for _ in range(steps):
            source = a if active.value == 0 else b
            target = b if active.value == 0 else a

            for i in range(start, stop):
                left = source[i - 1] if i > 0 else source[i]
                right = (
                    source[i + 1]
                    if i < size - 1
                    else source[i]
                )

                target[i] = (
                    left + source[i] + right
                ) // 3

            # All workers finish writing before buffer swap.
            barrier.wait()

            # Only worker 0 changes the active buffer.
            if start == 0:
                active.value = 1 - active.value

            # All workers see the new active buffer.
            barrier.wait()

    finally:
        shm_a.close()
        shm_b.close()


def simulate(p):
    initial = bytes(
        (i * 17 + 31) % 256
        for i in range(SIZE)
    )

    shm_a = shared_memory.SharedMemory(
        create=True,
        size=SIZE
    )

    shm_b = shared_memory.SharedMemory(
        create=True,
        size=SIZE
    )

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(p)
    active = ctx.Value("i", 0)

    processes = []

    try:
        # Initialize both shared memory buffers.
        copy_to_shared_memory(shm_a, initial)
        copy_to_shared_memory(shm_b, initial)

        start_time = time.perf_counter_ns()

        for w in range(p):
            start = SIZE * w // p
            stop = SIZE * (w + 1) // p

            proc = ctx.Process(
                target=shm_worker,
                args=(
                    shm_a.name,
                    shm_b.name,
                    SIZE,
                    STEPS,
                    start,
                    stop,
                    barrier,
                    active
                )
            )

            proc.start()
            processes.append(proc)

        for proc in processes:
            proc.join()

        elapsed = time.perf_counter_ns() - start_time

        failed = [
            (proc.pid, proc.exitcode)
            for proc in processes
            if proc.exitcode != 0
        ]

        if failed:
            raise RuntimeError(
                f"SharedMemory worker failure: {failed}"
            )

        # Select the final buffer.
        final_buffer = (
            shm_a.buf
            if active.value == 0
            else shm_b.buf
        )

        # Hash only the actual SIZE bytes.
        result = bytes(final_buffer[:SIZE])
        h = hashlib.sha256(result).hexdigest()

        return elapsed, h

    finally:
        # Stop any remaining workers.
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
                proc.join()

        shm_a.close()
        shm_b.close()

        shm_a.unlink()
        shm_b.unlink()


def main():
    for p in PS:
        for trial in range(1, TRIALS + 1):

            elapsed, h = simulate(p)

            log_trial(
                "task3",
                p,
                trial,
                elapsed,
                h,
                extra={
                    "grid_size": SIZE,
                    "steps": STEPS,
                    "communication": "SharedMemory",
                    "barrier": True
                }
            )

    print("Task 3 completed")


if __name__ == "__main__":
    main()
