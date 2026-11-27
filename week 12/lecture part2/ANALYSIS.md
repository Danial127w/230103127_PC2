# Cache Line & False Sharing Mechanics in Multi-Core Python

## 1. System Configuration

- CPU: Apple M1
- Architecture: ARM64
- Logical CPU cores: 8
- Cache line size: 128 bytes
- Number of threads: 4
- Iterations per thread: 60,000,000
- Python: 3.13.5
- NumPy: 2.5.5
- Numba: 0.68.1
- llvmlite: 0.50.0

## 2. Benchmark Results

The following results were obtained during the recorded benchmark run.

| Configuration | Elapsed time (ns) | ns/update | Parity |
|---|---:|---:|---|
| Stride 1 | 331,250 | 0.0014 | True |
| Stride 4 | 303,459 | 0.0013 | True |
| Stride 8 | 238,416 | 0.0010 | True |
| Stride 16 | 171,375 | 0.0007 | True |
| Private baseline | 195,959 | 0.0008 | True |

## 3. Parity Verification

All stride configurations produced matching final values in the recorded run.

The private baseline also matched the reference values.

Exact parity: True.

## 4. LLVM Audit

The recorded LLVM audit reported:

- Native i64 load count: 2
- Native i64 store count: 1
- Python object fallback detected: True
- Verification passed: False

The audit did not pass. Further investigation is required to establish that the benchmark uses the intended native operations without Python object fallback.

## 5. Analysis

The measured times show lower elapsed time at larger strides in this run. However, the absolute execution times and nanoseconds per update are not physically credible for 60 million updates per thread.

This suggests that compiler optimization may have removed or simplified part of the intended workload. Therefore, these timing results cannot be used as reliable evidence of false-sharing performance.

A corrected benchmark using explicit volatile memory operations is required before drawing a final performance conclusion.

## 6. Conclusion

The project successfully produced the Python benchmark script and JSON manifest, and the recorded parity checks passed.

However, the LLVM audit failed and the timing measurements require correction. The experiment is therefore preliminary and is not considered fully verified.
