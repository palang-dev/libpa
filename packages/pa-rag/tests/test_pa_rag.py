"""Standalone end-to-end tests for zero-libc pa-ragd and pa-search."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent.parent
BUILD_SH = PKG_DIR / "build.sh"
RAGD_BIN = PKG_DIR / "build" / "pa-ragd"
SEARCH_BIN = PKG_DIR / "build" / "pa-search"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestPaRagStandalone(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        subprocess.run(["bash", str(BUILD_SH)], check=True)
        assert RAGD_BIN.is_file(), f"missing {RAGD_BIN}"
        assert SEARCH_BIN.is_file(), f"missing {SEARCH_BIN}"

    def test_ragd_and_pa_search_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            data_dir = tdp / "console_data"
            rag_dir = data_dir / "rag"
            rag_dir.mkdir(parents=True)
            proj_dir = tdp / "demo_repo"
            proj_dir.mkdir()
            (proj_dir / "engine.pa").write_text(
                "def fast_kernel_demo(x: int) -> int:\n    return x * 7\n",
                encoding="utf-8",
            )
            (proj_dir / "README.md").write_text(
                "# Demo Project\n\n## Zero-Copy Notes\nUses fs_mmap_ro for zero-copy reading.\n",
                encoding="utf-8",
            )

            corpus = rag_dir / "corpus_all.bin"
            syns = rag_dir / "synonyms_all.tsv"
            corpus.write_text(
                "\x1eCHUNK\nwg1\ndoc:README.md#0\ndoc\nREADME.md\nREADME.md · Zero-Copy Notes\n2026-12-09\n"
                "Uses fs_mmap_ro for zero-copy reading.\n"
                "\x1eCHUNK\nwg1\ncode:engine.pa#0\ncode\nengine.pa:L1-L2\ndef fast_kernel_demo(x: int) -> int:\n2026-12-09\n"
                "def fast_kernel_demo(x: int) -> int:\n    return x * 7\n"
                "\x1eCHUNK\nwg1\nsess:s1:1\nsession\ns1\n[chat] Architecture Decision\n2026-12-09\n"
                "Q: Which backend for dev?\nA: Use --backend fast zero-libc.\n"
                "\x1eCHUNK\nwg2\ndoc:secret.md#0\ndoc\nsecret.md\nSecret WG2\n2026-12-09\n"
                "fast_kernel_demo SECRET_WG2_MARKER must not leak into wg1.\n",
                encoding="utf-8",
            )
            syns.write_text("wg1\t零拷贝\tfs_mmap_ro\n", encoding="utf-8")

            port = _free_port()
            proc = subprocess.Popen(
                [str(RAGD_BIN), "--host", "127.0.0.1", "--port", str(port), "--corpus", str(corpus), "--syns", str(syns)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                # Wait for health
                deadline = time.monotonic() + 2.0
                health = None
                while time.monotonic() < deadline:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.5) as r:
                            health = json.loads(r.read())
                            break
                    except Exception:
                        time.sleep(0.03)
                self.assertIsNotNone(health)
                assert health is not None
                self.assertTrue(health["ok"])
                self.assertEqual(health["chunks"], 4)

                # Write daemon.tsv for pa-search auto-discovery
                (rag_dir / "daemon.tsv").write_text(
                    f"PORT\t{port}\nPID\t{proc.pid}\nWG\twg1\t{proj_dir}\tdemo_repo\n",
                    encoding="utf-8",
                )

                env = os.environ.copy()
                env["PWD"] = str(proj_dir)
                env["AI_CONSOLE_DATA_DIR"] = str(data_dir)

                # 1. Code search via resident pa-ragd (--json)
                r1 = subprocess.run(
                    [str(SEARCH_BIN), "fast_kernel_demo", "--scope", "code", "--json", "--top", "5"],
                    cwd=str(proj_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                d1 = json.loads(r1.stdout)
                self.assertEqual(d1["mode"], "pa-ragd")
                self.assertTrue(d1["hits"])
                self.assertEqual(d1["hits"][0]["source"], "engine.pa:L1-L2")
                for h in d1["hits"]:
                    self.assertNotIn("SECRET_WG2_MARKER", h["body"])

                # 2. Synonym expansion via pa-ragd (--agent strict budget)
                r2 = subprocess.run(
                    [str(SEARCH_BIN), "零拷贝", "--scope", "docs", "--agent", "--max-chars", "500"],
                    cwd=str(proj_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("PA_SEARCH mode=pa-ragd scope=docs", r2.stdout)
                self.assertIn("README.md", r2.stdout)
                self.assertLessEqual(len(r2.stdout.encode("utf-8")), 700)

                # 3. Offline local-mmap fallback
                env_off = env.copy()
                env_off["AI_CONSOLE_DATA_DIR"] = str(tdp / "nonexistent")
                r3 = subprocess.run(
                    [str(SEARCH_BIN), "fast_kernel_demo", "--scope", "code", "--json"],
                    cwd=str(proj_dir),
                    env=env_off,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                d3 = json.loads(r3.stdout)
                self.assertEqual(d3["mode"], "local-mmap")
                self.assertTrue(d3["hits"])
                self.assertEqual(d3["hits"][0]["source"], "engine.pa")

                # 4. Clean shutdown
                req_sd = urllib.request.Request(f"http://127.0.0.1:{port}/api/shutdown", data=b"", method="POST")
                with urllib.request.urlopen(req_sd, timeout=2.0) as r:
                    self.assertTrue(json.loads(r.read())["ok"])
                proc.wait(timeout=2.0)
                self.assertEqual(proc.returncode, 0)
            finally:
                if proc.poll() is None:
                    proc.kill()


if __name__ == "__main__":
    unittest.main()
