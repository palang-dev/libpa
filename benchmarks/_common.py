"""Shared isolated-subprocess 4-way benchmark harness for libpa packages."""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SHARED_EXT = ".pyd" if sys.platform == "win32" else ".so"
EXE_EXT = ".exe" if sys.platform == "win32" else ""

PEAK_RSS_HELPER = r'''
import tracemalloc
try:
    import resource
except ImportError:
    resource = None
if resource is None:
    tracemalloc.start()


def peak_rss_mb() -> float:
    if resource is not None:
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except ImportError:
        _, peak = tracemalloc.get_traced_memory()
        return peak / (1024.0 * 1024.0)
'''


def find_pac() -> str:
    env = os.environ.get("PA_PAC")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("pac")
    if found:
        return found
    sibling = ROOT.parent / "pa" / ".venv" / "bin" / "pac"
    if sibling.is_file():
        return str(sibling)
    raise SystemExit("error: `pac` not found (install `pa-compiler` or set PA_PAC)")


def ensure_native_built(pkg_name: str) -> tuple[Path, Path]:
    pkg_dir = ROOT / "packages" / pkg_name
    py_root = pkg_dir / "python"
    mod_name = pkg_name.replace("-", "_")
    if not list((py_root / mod_name).glob(f"_native*{SHARED_EXT}")):
        subprocess.run([sys.executable, str(ROOT / "tools" / "build.py"), "build", pkg_name], check=True)
    return pkg_dir, py_root


def compile_bench_targets(pac: str, pkg_dir: Path, pure_pa_src: str, tmp_path: Path) -> tuple[Path, Path]:
    loop_so = tmp_path / f"custom_batch{SHARED_EXT}"
    subprocess.run(
        [
            pac, "build", "--shared", "--mode", "prod",
            "-I", str(pkg_dir / "pa"),
            str(pkg_dir / "loop-template" / "custom_batch.pa"),
            "-o", str(loop_so),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    pure_src = tmp_path / "bench_pure.pa"
    pure_src.write_text(pure_pa_src, encoding="utf-8")
    pure_bin = tmp_path / f"bench_pure{EXE_EXT}"
    subprocess.run(
        [
            pac, "build", "--mode", "prod",
            "-I", str(pkg_dir / "pa"),
            str(pure_src),
            "-o", str(pure_bin),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return loop_so, pure_bin


def run_py_worker(worker_code: str, argv: list[str], trials: int = 3) -> tuple[float, float, dict[str, Any]]:
    full_code = "import sys\n" + PEAK_RSS_HELPER + "\n" + worker_code
    times: list[float] = []
    rss_vals: list[float] = []
    last_rec: dict[str, Any] = {}
    for _ in range(trials):
        out = subprocess.check_output([sys.executable, "-c", full_code, *argv], text=True)
        last_rec = json.loads(out.strip())
        times.append(float(last_rec["ms"]))
        rss_vals.append(float(last_rec["rss_mb"]))
    return statistics.median(times), statistics.median(rss_vals), last_rec


def run_pure_pa_binary(bin_path: Path, trials: int = 3) -> tuple[float, float, str]:
    times: list[float] = []
    rss_vals: list[float] = []
    stdout_val = ""
    has_gnu_time = os.path.isfile("/usr/bin/time") and sys.platform.startswith("linux")
    for _ in range(trials):
        if has_gnu_time:
            t0 = time.perf_counter()
            proc = subprocess.run(["/usr/bin/time", "-v", str(bin_path)], capture_output=True, text=True, check=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            stdout_val = proc.stdout.strip()
            m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", proc.stderr)
            rss_mb = int(m.group(1)) / 1024.0 if m else 0.0
        else:
            t0 = time.perf_counter()
            stdout_val = subprocess.check_output([str(bin_path)], text=True).strip()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            rss_mb = 0.0
        times.append(elapsed_ms)
        rss_vals.append(rss_mb)
    return statistics.median(times), statistics.median(rss_vals), stdout_val


def print_4way_table(
    workload: str,
    trials: int,
    rows: list[tuple[str, str, float, float]],
) -> None:
    """Print standardized 4-row Markdown benchmark table.

    `rows` is a list of `(label, runtime, median_ms, rss_mb)` with Pure Python first.
    """
    base_ms = rows[0][2]
    print(f"Workload: {workload}")
    print(f"Methodology: isolated subprocess per mode, {trials}-run median (time.perf_counter + Peak RSS)\n")
    print("| Implementation | Runtime | Median Time | Speedup | Peak RSS |")
    print("|---|---|---:|---:|---:|")
    for idx, (label, runtime, ms, rss) in enumerate(rows):
        speedup = "1.0x" if idx == 0 else f"{base_ms / ms:.1f}x"
        rss_str = f"{rss:.1f} MB" if rss > 0 else "n/a"
        print(f"| {label} | {runtime} | {ms:.2f} ms | {speedup} | {rss_str} |")
