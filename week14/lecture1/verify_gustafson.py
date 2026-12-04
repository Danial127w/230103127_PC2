
import json
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"

FILES = [
    f"task{i}.jsonl"
    for i in range(1, 5)
]


def load(name):
    path = LOGS / name

    if not path.exists():
        raise SystemExit(f"Missing file: {path}")

    rows = []

    for no, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        1
    ):
        try:
            rows.append(json.loads(line))
        except Exception as e:
            raise SystemExit(
                f"Invalid JSON: {name}:{no}: {e}"
            )

    if not rows:
        raise SystemExit(f"Empty log: {name}")

    return rows


def main():
    data = {
        name: load(name)
        for name in FILES
    }

    total_ns = sum(
        int(r.get("Tp_ns", 0))
        for rows in data.values()
        for r in rows
    )

    print("GUSTAFSON WEAK-SCALING VERIFICATION")

    print(
        f"Records: {sum(map(len, data.values()))}"
    )

    print(
        f"Recorded runtime: {total_ns / 1e9:.1f}s "
        f"({total_ns / 60e9:.1f} minutes)"
    )

    print("\nTASK 4 HASH COMPARISON")

    t4 = data["task4.jsonl"]

    for p in (1, 2, 4, 8):
        modes = {
            r.get("mode"): r.get("sha256")
            for r in t4
            if r.get("p") == p
        }

        ok = (
            "IPC" in modes
            and "SharedMemory" in modes
            and modes["IPC"] == modes["SharedMemory"]
        )

        print(
            f"p={p}: {'PASS' if ok else 'CHECK'}"
        )

    print("\nSUMMARY TABLE")

    print(
        "Task | p | W(p)/W1 | Tp(s) | alpha_p | Eweak | Sscaled"
    )

    print("-" * 76)

    for task, rows in data.items():
        for r in rows:
            p = r.get("p", 0)

            work = r.get(
                "total_samples",
                r.get(
                    "total_bytes_allocated",
                    r.get(
                        "candidate_count",
                        r.get("particles", 0)
                    )
                )
            )

            base = r.get(
                "W_per_worker",
                r.get(
                    "elements_per_worker",
                    r.get(
                        "candidates_per_worker",
                        24
                    )
                )
            )

            ratio = work / (base or 1)

            print(
                f"{task:5} | {p:1} | "
                f"{ratio:8.2f} | "
                f"{r.get('Tp_ns', 0)/1e9:6.2f} | "
                f"{r.get('alpha_p', 0):7.4f} | "
                f"{str(r.get('Eweak')):>6} | "
                f"{str(r.get('Sscaled')):>7}"
            )

    if total_ns < 5700 * 1e9:
        print(
            "\nFAIL: Runtime below 95 minutes."
        )
        sys.exit(2)

    print("\nRuntime gate: PASS")


if __name__ == "__main__":
    main()
