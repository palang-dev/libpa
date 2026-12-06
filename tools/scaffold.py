#!/usr/bin/env python3
"""Zero-boilerplate package scaffolder for the libpa monorepo.

Generates a ready-to-check/build/test `<name>-pa` sub-package skeleton so authors and
AI agents spend tokens only on algorithm kernels, tests, and benchmarks.

Usage:
    python tools/scaffold.py <name>-pa [--description "..."] [--pep517] [--force]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGES_DIR = ROOT / "packages"
BENCHMARKS_DIR = ROOT / "benchmarks"


def _pyproject_setuptools(pkg: str, core: str, mod: str, desc: str) -> str:
    return f'''[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "{pkg}"
version = "0.1.0"
description = "{desc}"
readme = "README.md"
license = "MIT"
authors = [{{ name = "Pa Authors" }}]
requires-python = ">=3.10"
keywords = ["{core}", "pa", "pa-lang", "llvm", "native-extension", "zero-copy", "abi3"]
classifiers = [
    "Intended Audience :: Developers",
    "Operating System :: POSIX :: Linux",
    "Operating System :: MacOS",
    "Operating System :: Microsoft :: Windows",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Programming Language :: Python :: 3.14",
    "Typing :: Typed",
]

[project.urls]
Homepage = "https://palang.dev/libpa.html"
Documentation = "https://palang.dev/libpa.html"
Repository = "https://github.com/palang-dev/libpa"
Issues = "https://github.com/palang-dev/libpa/issues"
Compiler = "https://github.com/palang-dev/pa"

[project.entry-points."pa_lang.libs"]
{core} = "{mod}:_pa_libs_dir"

[tool.setuptools.packages.find]
where = ["python"]
include = ["{mod}*"]

[tool.setuptools.package-data]
"{mod}" = ["*.so", "*.pyd", "*.pyi", "py.typed", "_pa/*.pa"]
'''


def _pyproject_pep517(pkg: str, core: str, mod: str, desc: str) -> str:
    return f'''[build-system]
requires = ["pa-compiler>=0.1.5"]
build-backend = "pa_lang.pep517"

[project]
name = "{pkg}"
version = "0.1.0"
description = "{desc}"
readme = "README.md"
license = "MIT"
authors = [{{ name = "Pa Authors" }}]
requires-python = ">=3.10"
keywords = ["{core}", "pa", "pa-lang", "llvm", "native-extension", "zero-copy", "abi3"]
classifiers = [
    "Intended Audience :: Developers",
    "Operating System :: POSIX :: Linux",
    "Operating System :: MacOS",
    "Operating System :: Microsoft :: Windows",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Programming Language :: Python :: 3.14",
    "Typing :: Typed",
]

[project.urls]
Homepage = "https://palang.dev/libpa.html"
Documentation = "https://palang.dev/libpa.html"
Repository = "https://github.com/palang-dev/libpa"
Issues = "https://github.com/palang-dev/libpa/issues"
Compiler = "https://github.com/palang-dev/pa"

[project.entry-points."pa_lang.libs"]
{core} = "{mod}:_pa_libs_dir"

[tool.pa]
module = "{mod}"
binding = "binding/export.pa"
pa-dir = "pa"
'''


def _setup_py(pkg: str, mod: str) -> str:
    return f'''"""Build script for {pkg}: compiles binding/export.pa into a platform-tagged wheel."""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

PKG_ROOT = Path(__file__).resolve().parent
MOD_NAME = "{mod}"
USE_ABI3 = sys.version_info >= (3, 11)


def find_pac_cmd() -> list[str]:
    env = os.environ.get("PA_PAC")
    if env and os.path.isfile(env):
        return [env]
    if importlib.util.find_spec("pa_lang") is not None:
        return [sys.executable, "-m", "pa_lang.cli"]
    found = shutil.which("pac")
    if found:
        return [found]
    sibling = PKG_ROOT.parents[2] / "pa" / ".venv" / "bin" / "pac"
    if sibling.is_file():
        return [str(sibling)]
    raise RuntimeError("`pac` compiler not found (install `pa-compiler` or set PA_PAC)")


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


class BdistWheelAbi3(_bdist_wheel):
    def get_tag(self):
        python, abi, plat = super().get_tag()
        if USE_ABI3 and python.startswith("cp"):
            return "cp311", "abi3", plat
        return python, abi, plat


class BuildPaPackage(_build_py):
    def run(self) -> None:
        super().run()
        pac_cmd = find_pac_cmd()
        if USE_ABI3:
            ext_suffix = ".pyd" if sys.platform == "win32" else ".abi3.so"
        else:
            ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if sys.platform == "win32" else ".so")

        pkg_build_dir = (Path(self.build_lib) / MOD_NAME).resolve()
        pkg_build_dir.mkdir(parents=True, exist_ok=True)
        for stale in pkg_build_dir.glob("_native*"):
            stale.unlink()

        out_so = pkg_build_dir / f"_native{{ext_suffix}}"
        cmd = [
            *pac_cmd,
            "build",
            "--shared",
            *(["--abi3"] if USE_ABI3 else []),
            "--mode",
            "prod",
            "-I",
            str(PKG_ROOT / "pa"),
            str(PKG_ROOT / "binding" / "export.pa"),
            "-o",
            str(out_so),
        ]
        subprocess.run(cmd, check=True)

        pa_dest = pkg_build_dir / "_pa"
        if pa_dest.exists():
            shutil.rmtree(pa_dest)
        shutil.copytree(PKG_ROOT / "pa", pa_dest)


setup(
    distclass=BinaryDistribution,
    cmdclass={{"build_py": BuildPaPackage, "bdist_wheel": BdistWheelAbi3}},
)
'''


def scaffold(pkg: str, description: str, use_pep517: bool, force: bool, out_root: Path | None = None) -> Path:
    if not re.match(r"^[a-z][a-z0-9_]*-pa$", pkg):
        raise SystemExit(f"error: package name must match '<name>-pa' (got '{pkg}')")
    core = pkg[:-3]
    mod = pkg.replace("-", "_")
    base_pkgs = (out_root / "packages") if out_root else PACKAGES_DIR
    base_bench = (out_root / "benchmarks") if out_root else BENCHMARKS_DIR
    pkg_dir = base_pkgs / pkg
    if pkg_dir.exists() and not force:
        raise SystemExit(f"error: {pkg_dir} already exists (pass --force to overwrite)")

    files: dict[Path, str] = {
        pkg_dir / "pa" / f"{core}.pa": (
            f"# Pure Pa kernels for {pkg}.\n"
            "# Zero @export, zero Python runtime dependency.\n\n"
            "def compute_item(x) -> float:\n"
            "    return x * 2.0\n"
        ),
        pkg_dir / "binding" / "export.pa": (
            f"# Thin @export binding layer for {pkg}.\n"
            f"from {core} import compute_item\n\n\n"
            "@export\n"
            "def compute_single_export(x: float) -> float:\n"
            "    return compute_item(x)\n"
        ),
        pkg_dir / "python" / mod / "__init__.py": (
            f'"""{mod} — Native LLVM-compiled kernels for Python & Pa."""\n'
            "from __future__ import annotations\n\n"
            "from pathlib import Path\n\n"
            "from . import _native\n\n"
            '__all__ = ["compute_item", "pa_lib_dir"]\n\n\n'
            "def pa_lib_dir() -> Path:\n"
            f'    """Return the directory containing {pkg}\'s pure Pa source files (`pa/`)."""\n'
            '    bundled = Path(__file__).resolve().parent / "_pa"\n'
            "    if bundled.is_dir():\n"
            "        return bundled\n"
            '    return Path(__file__).resolve().parents[2] / "pa"\n\n\n'
            "def _pa_libs_dir() -> str:\n"
            f'    """Entry point for `pa_lang.libs` static imports (`from {core} import ...`)."""\n'
            "    return str(pa_lib_dir())\n\n\n"
            "def compute_item(x: float) -> float:\n"
            "    return _native.compute_single_export(float(x))\n"
        ),
        pkg_dir / "python" / mod / "__init__.pyi": "from pathlib import Path\ndef compute_item(x: float) -> float: ...\ndef pa_lib_dir() -> Path: ...\n",
        pkg_dir / "python" / mod / "py.typed": "",
        pkg_dir / "loop-template" / "custom_batch.pa": (
            f"# Custom batch-loop template for {pkg}.\n"
            f"from {core} import compute_item\n\n\n"
            "@export\n"
            "def run_batch(xs: span[float], out: span[float]) -> int:\n"
            "    n = len(xs)\n"
            "    if len(out) != n:\n"
            "        return -1\n"
            "    # === BEGIN USER LOOP BODY (edit scoring / filter logic freely) ===\n"
            "    for i in range(n):\n"
            "        out[i] = compute_item(xs[i])\n"
            "    # === END USER LOOP BODY ===\n"
            "    return n\n"
        ),
        pkg_dir / "loop-template" / "pyproject.toml": (
            "[build-system]\n"
            'requires = ["setuptools>=68", "wheel"]\n'
            'build-backend = "setuptools.build_meta"\n\n'
            "[project]\n"
            f'name = "my-custom-{core}-batch"\n'
            'version = "0.1.0"\n'
            f'description = "Custom native batch loop built from {pkg} loop-template"\n'
            'readme = "README.md"\n'
            'requires-python = ">=3.11"\n\n'
            "[tool.setuptools]\n"
            "py-modules = []\n"
        ),
        pkg_dir / "loop-template" / "README.md": (
            f"# `{pkg}` Custom Batch Loop Template\n\n"
            "Edit only the marked loop body in [`custom_batch.pa`](./custom_batch.pa) and compile:\n\n"
            "```bash\n"
            "pac build --shared --mode prod -I ../pa custom_batch.pa -o custom_batch.so\n"
            "```\n"
        ),
        pkg_dir / "tests" / f"test_{core}_pure.pa": (
            f"# Pure Pa standalone test for {pkg}.\n"
            f"from {core} import compute_item\n\n\n"
            "def main() -> int:\n"
            "    if compute_item(3.0) != 6.0:\n"
            "        return 1\n"
            f'    print("pure pa {core} tests ok")\n'
            "    return 0\n"
        ),
        pkg_dir / "tests" / f"test_{mod}.py": (
            f'"""Differential, adversarial, and loop-template E2E tests for {pkg}."""\n'
            "from __future__ import annotations\n\n"
            "import importlib.util\n"
            "import shutil\n"
            "import subprocess\n"
            "import sys\n"
            "from array import array\n"
            "from pathlib import Path\n\n"
            "import pytest\n\n"
            f"import {mod}\n\n"
            "PKG_ROOT = Path(__file__).resolve().parent.parent\n\n\n"
            "def test_package_name_and_pa_libs_entry() -> None:\n"
            f'    assert {mod}.__name__ == "{mod}"\n'
            f'    assert (Path({mod}._pa_libs_dir()) / "{core}.pa").is_file()\n\n\n'
            "def test_basic_compute() -> None:\n"
            f"    assert {mod}.compute_item(3.0) == 6.0\n\n\n"
            "def test_loop_template_end_to_end(tmp_path: Path) -> None:\n"
            '    pac = shutil.which("pac")\n'
            "    if pac is None:\n"
            '        cand = Path(sys.executable).parent / "pac"\n'
            "        if cand.is_file():\n"
            "            pac = str(cand)\n"
            "    if pac is None:\n"
            '        pytest.skip("pac not found")\n'
            '    template = PKG_ROOT / "loop-template" / "custom_batch.pa"\n'
            '    ext = ".pyd" if sys.platform == "win32" else ".so"\n'
            '    so_path = tmp_path / f"custom_batch{ext}"\n'
            "    subprocess.run(\n"
            f'        [pac, "build", "--shared", "--mode", "prod", "-I", {mod}._pa_libs_dir(), str(template), "-o", str(so_path)],\n'
            "        check=True,\n"
            "    )\n"
            '    spec = importlib.util.spec_from_file_location("custom_batch", so_path)\n'
            "    assert spec is not None and spec.loader is not None\n"
            "    mod_batch = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(mod_batch)\n"
            '    xs = array("d", [1.0, 2.5, 4.0])\n'
            '    out = array("d", [0.0]) * len(xs)\n'
            "    assert mod_batch.run_batch(xs, out) == 3\n"
            "    assert list(out) == [2.0, 5.0, 8.0]\n"
        ),
        pkg_dir / "pyproject.toml": (
            _pyproject_pep517(pkg, core, mod, description)
            if use_pep517
            else _pyproject_setuptools(pkg, core, mod, description)
        ),
        pkg_dir / "README.md": (
            f"# `{pkg}`\n\n"
            f"{description}\n\n"
            "> **Origin & Attribution**\n"
            "> - **Algorithm**: TODO\n"
            "> - **Implementation**: 100% clean-room implementation in pure **Pa** (`.pa`), compiled via LLVM `-O2`.\n"
            "> - **License**: MIT\n"
        ),
        base_bench / f"bench_{core}.py": (
            "#!/usr/bin/env python3\n"
            f'"""Isolated 4-way benchmark for {pkg}."""\n'
            "from __future__ import annotations\n\n"
            "import tempfile\n"
            "from pathlib import Path\n\n"
            "from _common import (\n"
            "    compile_bench_targets,\n"
            "    ensure_native_built,\n"
            "    find_pac,\n"
            "    print_4way_table,\n"
            "    run_pure_pa_binary,\n"
            "    run_py_worker,\n"
            ")\n\n"
            "# TODO: implement WORKER_CODE and PURE_PA_BENCH, assert output parity, and call print_4way_table().\n"
        ),
    }

    if not use_pep517:
        files[pkg_dir / "setup.py"] = _setup_py(pkg, mod)

    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    return pkg_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Scaffold a new <name>-pa package in libpa")
    ap.add_argument("package", help="Package name ending in -pa (e.g. fft-pa)")
    ap.add_argument("--description", default="Fast native LLVM-compiled library for Python & Pa")
    ap.add_argument("--pep517", action="store_true", help="Use zero-setup.py pa_lang.pep517 build backend (requires pa-compiler>=0.1.5)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing package directory")
    ap.add_argument("--out-root", type=Path, default=None, help="Override monorepo root (for testing)")
    args = ap.parse_args()
    pkg_dir = scaffold(args.package, args.description, args.pep517, args.force, args.out_root)
    print(f"Scaffolded {pkg_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
