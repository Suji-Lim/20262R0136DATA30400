
"""Reconstruct E05 and run the V9 replay pipeline."""

import argparse
import hashlib
import subprocess
import sys

from pathlib import Path

EXPECTED_SHA = (
    "6b276c5e20563bd68a781cb719e83a64b"
    "4857d5738e5ce5558684ac7f0e2740f"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--verify-csv",
        type=Path,
        required=True
    )

    parser.add_argument(
        "inference_args",
        nargs=argparse.REMAINDER
    )

    args = parser.parse_args()

    repo = Path(__file__).resolve().parent
    inputs = args.input_dir.resolve()
    work = args.work_dir.resolve()
    csv_path = args.verify_csv.resolve()

    work.mkdir(parents=True, exist_ok=True)

    e05 = work / "e05_rebuilt_top200.npy"

    extra = args.inference_args

    if extra and extra[0] == "--":
        extra = extra[1:]

    if any(
        x == "--e05-ranked"
        or x.startswith("--e05-ranked=")
        for x in extra
    ):
        raise ValueError(
            "E05 ranking must be reconstructed."
        )

    if csv_path.exists():
        raise FileExistsError(
            "Use a new output CSV path."
        )

    subprocess.run(
        [
            sys.executable,
            "-m", "data304.replay_e05",
            "--input-dir", str(inputs),
            "--output", str(e05)
        ],
        cwd=repo,
        check=True
    )

    subprocess.run(
        [
            sys.executable,
            "-m", "data304.inference",
            "--e05-ranked", str(e05),
            *extra
        ],
        cwd=repo,
        check=True
    )

    assert csv_path.is_file()

    actual = hashlib.sha256(
        csv_path.read_bytes()
    ).hexdigest()

    print("Expected SHA256:", EXPECTED_SHA)
    print("Actual SHA256:  ", actual)

    if actual != EXPECTED_SHA:
        raise RuntimeError(
            "Final CSV hash mismatch"
        )

    print("[PASS] FINAL CSV BYTE-EXACT")


if __name__ == "__main__":
    main()
