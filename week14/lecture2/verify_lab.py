
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"

FILES = [
    "task1.jsonl",
    "task2.jsonl",
    "task3.jsonl",
    "task4.jsonl"
]


def load_logs():
    data = {}

    for name in FILES:
        path = LOGS / name

        if not path.exists():
            raise SystemExit(f"Missing: {name}")

        records = []

        with open(path, encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))

        if not records:
            raise SystemExit(f"Empty: {name}")

        data[name] = records

    return data


def check_stencil_hashes(data):
    task2 = data["task2.jsonl"]
    task3 = data["task3.jsonl"]

    hashes2 = {
        r["p"]: r["sha256"]
        for r in task2
        if r["trial"] == 1
    }

    hashes3 = {
        r["p"]: r["sha256"]
        for r in task3
        if r["trial"] == 1
    }

    print("\nTASK 2 vs TASK 3 HASH CHECK")

    for p in (1, 2, 4, 8):
        ok = (
            p in hashes2
            and p in hashes3
            and hashes2[p] == hashes3[p]
        )

        print(
            f"p={p}: {'PASS' if ok else 'FAIL'}"
        )

    return all(
        hashes2.get(p) == hashes3.get(p)
        for p in (1, 2, 4, 8)
    )


def main():
    data = load_logs()

    total_ns = sum(
        r.get("wall_time_ns", 0)
        for records in data.values()
        for r in records
    )

    print("=" * 75)
    print("KARP-FLATT SCALABILITY VERIFICATION")
    print("=" * 75)

    print(
        f"Total recorded time: "
        f"{total_ns / 1e9:.2f} seconds"
    )

    print(
        f"Total minutes: {total_ns / 60e9:.2f}"
    )

    print("\nEXECUTION SUMMARY")

    print(
        "Task | p | Trial | Time(s) | Speedup | Efficiency | Karp-Flatt"
    )

    print("-" * 75)

    for name, records in data.items():
        for r in records:
            m = r.get("speedup", 0)
            e = r.get("efficiency", 0)
            k = r.get("karp_flatt", 0)

            print(
                f"{name:12} | "
                f"{r.get('p', 0):2} | "
                f"{str(r.get('trial', '-')):5} | "
                f"{r.get('wall_time_ns', 0)/1e9:8.2f} | "
                f"{m:8.3f} | "
                f"{e:10.3f} | "
                f"{k:10.4f}"
            )

    hash_ok = check_stencil_hashes(data)

    print("\nFINAL VERIFICATION")

    runtime_ok = total_ns >= 7000 * 1e9

    print(
        f"Runtime >= 7000 seconds: "
        f"{'PASS' if runtime_ok else 'FAIL'}"
    )

    print(
        f"Stencil hash parity: "
        f"{'PASS' if hash_ok else 'FAIL'}"
    )

    if not runtime_ok or not hash_ok:
        sys.exit(1)

    print("\nVERIFICATION PASSED")


if __name__ == "__main__":
    main()
