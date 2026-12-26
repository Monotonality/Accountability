"""Double-click launcher for Accountability (runs tracker + local dashboard)."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import traceback
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent


def _find_venv_python() -> Path | None:
    candidates = [
        REPO_ROOT / ".venv" / "Scripts" / "python.exe",
        REPO_ROOT / ".venv" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _pause_if_interactive() -> None:
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            input("\nPress Enter to close...")
        except (EOFError, KeyboardInterrupt):
            pass


def main() -> int:
    os.chdir(REPO_ROOT)

    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetConsoleTitleW("Accountability")
        except Exception:
            pass

    venv_python = _find_venv_python()
    if venv_python is not None and Path(sys.executable).resolve() != venv_python.resolve():
        return subprocess.call([str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    exit_code = 0
    try:
        from scripts.run import main as run_main

        run_main()
    except KeyboardInterrupt:
        print("\nAccountability stopped.")
    except SystemExit as exc:
        if isinstance(exc.code, int):
            exit_code = exc.code
        elif exc.code:
            print(exc.code, file=sys.stderr)
            exit_code = 1
        if exit_code != 0:
            _pause_if_interactive()
    except Exception:
        traceback.print_exc()
        exit_code = 1
        _pause_if_interactive()

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
