import os
import sys
import json
import time
import hashlib
import platform
import threading
import subprocess
import resource
import numpy as np

from numba import njit, uint64, types
from numba.extending import intrinsic
from llvmlite import ir

GIT_USERNAME = "Danial127w"
NUM_THREADS = 4
ITERATIONS_PER_THREAD = 60_000_000
STRIDES = (1, 4, 8, 16)


def detect_cache_line_size():
    linux_path = "/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size"

    if os.path.exists(linux_path):
        with open(linux_path, "r", encoding="utf-8") as f:
            return int(f.read().strip())

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.cachelinesize"],
                encoding="utf-8"
            )
            return int(out.strip())
        except Exception:
            pass

    return 64


def aligned_uint64_array(size, alignment=128):
    raw = np.zeros(size * 8 + alignment, dtype=np.uint8)
    offset = (-raw.ctypes.data) % alignment
    arr = raw[offset:offset + size * 8].view(np.uint64)
    assert arr.ctypes.data % alignment == 0
    return arr


def init_system_context(git_user):
    assert git_user and git_user != "REPLACE_WITH_YOUR_GIT_USERNAME"

    logical_cores = os.cpu_count() or 1
    if logical_cores < NUM_THREADS:
        raise RuntimeError("At least four logical CPU cores are required.")

    line_size = detect_cache_line_size()
    cpu_sig = f"{platform.machine()}::{platform.processor()}::{logical_cores}"
    digest = hashlib.sha256(f"{git_user}::{cpu_sig}".encode()).hexdigest()
    instance_seed = int(digest[:16], 16)

    affinity_supported = hasattr(os, "sched_setaffinity")

    return {
        "git_username": git_user,
        "logical_cores": logical_cores,
        "cpu_model": cpu_sig,
        "architecture": platform.machine(),
        "cache_line_size_bytes": line_size,
        "instance_seed": instance_seed,
        "affinity_supported": affinity_supported
    }


@intrinsic
def volatile_increment(typingctx, buffer, slot):
    sig = types.void(buffer, types.int64)

    def codegen(context, builder, signature, args):
        array = context.make_array(signature.args[0])(context, builder, args[0])
        ptr = builder.gep(array.data, [args[1]])
        old = builder.load(ptr)
        old.volatile = True
        new = builder.add(old, ir.Constant(old.type, 1))
        store = builder.store(new, ptr)
        store.volatile = True
        return context.get_dummy_value()

    return sig, codegen


@njit(inline="never")
def update_shared_slot(buffer, slot):
    volatile_increment(buffer, slot)


@njit(nogil=True)
def worker_strided_accumulate(buffer, slot, iters, thread_seed):
    buffer[slot] = np.uint64(thread_seed)
    for i in range(iters):
        update_shared_slot(buffer, slot)


@njit(nogil=True)
def worker_private_accumulate(buffer, slot, iters, thread_seed):
    accumulator = np.uint64(thread_seed)
    for i in range(iters):
        accumulator += np.uint64(1)
    buffer[slot] = accumulator


def run_threads(kernel, buffer, slots, iterations, seeds):
    threads = []

    for i in range(NUM_THREADS):
        t = threading.Thread(
            target=kernel,
            args=(buffer, slots[i], iterations, seeds[i])
        )
        threads.append(t)

    usage_before = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter_ns()

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    elapsed = time.perf_counter_ns() - start
    usage_after = resource.getrusage(resource.RUSAGE_SELF)

    context_switches = {
        "voluntary": usage_after.ru_nvcsw - usage_before.ru_nvcsw,
        "involuntary": usage_after.ru_nivcsw - usage_before.ru_nivcsw
    }

    return elapsed, context_switches


def run_stride_benchmark(context):
    seeds = [
        (context["instance_seed"] + i * 101) & 0xFFFFFFFF
        for i in range(NUM_THREADS)
    ]

    results = {}
    final_values = {}

    for stride in STRIDES:
        slots = [i * stride for i in range(NUM_THREADS)]
        buffer = aligned_uint64_array(NUM_THREADS * stride + 1)

        elapsed, switches = run_threads(
            worker_strided_accumulate,
            buffer,
            slots,
            ITERATIONS_PER_THREAD,
            seeds
        )

        expected = [
            np.uint64(seeds[i]) + np.uint64(ITERATIONS_PER_THREAD)
            for i in range(NUM_THREADS)
        ]
        actual = [int(buffer[slot]) for slot in slots]

        final_values[str(stride)] = actual

        results[str(stride)] = {
            "elapsed_ns": elapsed,
            "elapsed_seconds": elapsed / 1e9,
            "ns_per_update": elapsed / (NUM_THREADS * ITERATIONS_PER_THREAD),
            "context_switches": switches,
            "parity_passed": actual == [int(x) for x in expected]
        }

        print(
            f"stride={stride:2d} | {elapsed:,} ns | "
            f"{elapsed / (NUM_THREADS * ITERATIONS_PER_THREAD):.4f} ns/update "
            f"| parity={actual == [int(x) for x in expected]}"
        )

    return results, final_values, seeds


def run_private_baseline(seeds):
    buffer = aligned_uint64_array(NUM_THREADS * 16 + 1)
    slots = [i * 16 for i in range(NUM_THREADS)]

    elapsed, switches = run_threads(
        worker_private_accumulate,
        buffer,
        slots,
        ITERATIONS_PER_THREAD,
        seeds
    )

    expected = [
        int(np.uint64(seeds[i]) + np.uint64(ITERATIONS_PER_THREAD))
        for i in range(NUM_THREADS)
    ]
    actual = [int(buffer[slot]) for slot in slots]

    result = {
        "elapsed_ns": elapsed,
        "elapsed_seconds": elapsed / 1e9,
        "ns_per_update": elapsed / (NUM_THREADS * ITERATIONS_PER_THREAD),
        "context_switches": switches,
        "parity_passed": actual == expected
    }

    print(
        f"private baseline | {elapsed:,} ns | "
        f"{result['ns_per_update']:.4f} ns/update "
        f"| parity={result['parity_passed']}"
    )

    return result, actual


def audit_llvm_and_parity(stride_values, private_values):
    reference = stride_values["8"]
    parity = all(values == reference for values in stride_values.values())
    parity = parity and private_values == reference

    worker_sig = list(worker_strided_accumulate.overloads.keys())[0]
    helper_sig = list(update_shared_slot.overloads.keys())[0]

    worker_llvm = str(worker_strided_accumulate.inspect_llvm(worker_sig))
    helper_llvm = str(update_shared_slot.inspect_llvm(helper_sig))
    llvm_text = (worker_llvm + "\\n" + helper_llvm).lower()

    fallback = any(x in llvm_text for x in (
        "pyobject", "py_none", "py_unicode", "py_long",
        "pythonapi", "numba_py_"
    ))

    audit = {
        "helper_native_i64_load_count": helper_llvm.count("load i64"),
        "helper_native_i64_store_count": helper_llvm.count("store i64"),
        "python_object_fallback_detected": fallback
    }

    passed = (
        parity
        and audit["helper_native_i64_load_count"] > 0
        and audit["helper_native_i64_store_count"] > 0
        and not fallback
    )
    return passed, parity, audit


def main():
    context = init_system_context(GIT_USERNAME)

    print("\n========== SYSTEM CONTEXT ==========")
    print(json.dumps(context, indent=2))
    print(f"Threads: {NUM_THREADS}")
    print(f"Iterations per thread: {ITERATIONS_PER_THREAD:,}")

    print("\n========== WARM-UP / JIT COMPILATION ==========")
    warm = aligned_uint64_array(32)
    worker_strided_accumulate(warm, 0, 10, 1)
    worker_private_accumulate(warm, 16, 10, 1)
    print("Numba kernels compiled.")

    print("\n========== STRIDE BENCHMARK ==========")
    stride_results, stride_values, seeds = run_stride_benchmark(context)

    print("\n========== PRIVATE BASELINE ==========")
    private_result, private_values = run_private_baseline(seeds)

    print("\n========== LLVM & PARITY AUDIT ==========")
    passed, parity, llvm_audit = audit_llvm_and_parity(
        stride_values, private_values
    )

    slowdown = (
        stride_results["1"]["elapsed_ns"] /
        stride_results["8"]["elapsed_ns"]
    )

    print("Exact parity:", parity)
    print("Stride 1 / stride 8 slowdown:", round(slowdown, 4))
    print("LLVM audit:", json.dumps(llvm_audit, indent=2))
    print("Verification passed:", passed)

    manifest = {
        **context,
        "num_threads": NUM_THREADS,
        "iterations_per_thread": ITERATIONS_PER_THREAD,
        "stride_results": stride_results,
        "private_baseline": private_result,
        "stride_final_values": stride_values,
        "private_final_values": private_values,
        "stride_1_vs_stride_8_slowdown": slowdown,
        "exact_state_parity": parity,
        "llvm_audit": llvm_audit,
        "verification_passed": passed
    }

    with open("cache_lab_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nManifest saved: cache_lab_manifest.json")


if __name__ == "__main__":
    main()
