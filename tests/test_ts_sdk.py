import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(("tool", "argument"), [("tsc", "--noEmit"), ("vitest", "run")])
def test_ts_sdk(tool: str, argument: str) -> None:
    ts_dir = Path(__file__).resolve().parents[1] / "ts"
    bin_dirs = [root / "node_modules" / ".bin" for root in (ts_dir, ts_dir.parent)]
    executable = next(
        (
            path
            for directory in bin_dirs
            if (path := directory / tool).is_file() and os.access(path, os.X_OK)
        ),
        None,
    )
    assert executable is not None, f"{tool} missing from {bin_dirs}"

    result = subprocess.run(
        [executable, argument],
        cwd=ts_dir,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, f"{tool} {argument}\n{result.stdout}\n{result.stderr}"
