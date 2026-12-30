"""Helper that runs marrow check and pytest across all progress-prize tests, writing logs via Python open() so mlab tracks provenance cleanly."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TRACK_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = TRACK_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_and_save(cmd: list[str], log_path: Path) -> int:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = proc.stdout + (("\n" + proc.stderr) if proc.stderr else "")
    with log_path.open("w", encoding="utf-8") as fh:
        fh.write(combined)
    sys.stdout.write(combined)
    return int(proc.returncode)


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    rc = 0
    if mode in ("all", "marrow"):
        marrow_bin = str(Path.home() / ".marrow" / "marrow")
        rc |= run_and_save(
            [marrow_bin, "check", str(TRACK_ROOT / "proofs" / "recto_snap_bounds.mw")],
            RESULTS_DIR / "marrow_check.log",
        )
    if mode in ("all", "pytest"):
        test_files = sorted(
            str(p)
            for p in [
                *(TRACK_ROOT / "tests").glob("test_*.py"),
                *(TRACK_ROOT / "villa_bugfixes").glob("test_*.py"),
            ]
        )
        rc |= run_and_save(
            [sys.executable, "-m", "pytest", "-v", *test_files],
            RESULTS_DIR / "pytest.log",
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
