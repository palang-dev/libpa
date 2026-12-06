"""Differential, adversarial, and loop-template E2E tests for ahocorasick-pa."""

from __future__ import annotations

import importlib.util
import random
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

import ahocorasick_pa as ac

PKG_ROOT = Path(__file__).resolve().parent.parent


def _py_ref_find_all(text: bytes, patterns: list[bytes]) -> list[tuple[int, int, int]]:
    hits: list[tuple[int, int, int]] = []
    for end in range(1, len(text) + 1):
        for pid, pat in enumerate(patterns):
            plen = len(pat)
            if end >= plen and text[end - plen : end] == pat:
                hits.append((end - plen, end, pid))
    return hits


def test_package_metadata_and_pa_lib_dir() -> None:
    pa_dir = ac.pa_lib_dir()
    assert pa_dir.is_dir()
    assert (pa_dir / "ahocorasick.pa").is_file()


def test_classic_aho_corasick_ushers() -> None:
    pats = [b"he", b"she", b"his", b"hers"]
    auto = ac.Automaton(pats)
    assert auto.n_patterns == 4
    assert auto.n_states > 1
    assert auto.count(b"ushers") == 3
    first = auto.find_first(b"ushers")
    assert first is not None and first.end == 4
    got = {(m.start, m.end, m.pattern_id) for m in auto.find_all(b"ushers")}
    expected = set(_py_ref_find_all(b"ushers", pats))
    assert got == expected
    assert auto.find_first(b"xyz") is None
    assert auto.find_all(b"xyz") == []
    assert auto.count(b"") == 0


def test_differential_random_overlapping_and_binary_bytes() -> None:
    rng = random.Random(2026)
    alphabet = [b"a", b"b", b"c", b"\x00", b"\xff"]
    for _ in range(15):
        n_pats = rng.randint(1, 20)
        pats = [
            b"".join(rng.choice(alphabet) for _ in range(rng.randint(1, 7)))
            for _ in range(n_pats)
        ]
        # include deliberate duplicates and prefix/suffix overlaps
        pats.append(pats[0])
        text = b"".join(rng.choice(alphabet) for _ in range(rng.randint(0, 120)))
        auto = ac.Automaton(pats)
        ref = _py_ref_find_all(text, pats)
        assert auto.count(text) == len(ref)
        got = [(m.start, m.end, m.pattern_id) for m in auto.find_all(text)]
        assert sorted(got) == sorted(ref)
        first = auto.find_first(text)
        if not ref:
            assert first is None
        else:
            assert first is not None
            assert first.end == min(e for _, e, _ in ref)
            assert (first.start, first.end, first.pattern_id) in ref


def test_batch_and_utf8_parity() -> None:
    pats = ["alpha", "beta", "alphabet", "你好"]
    auto = ac.Automaton(pats)
    docs = ["alphabet soup", "beta beta", "", "你好 alphabet", "none"]
    expected = [auto.count(d) for d in docs]
    assert auto.count_batch(docs) == expected


def test_adversarial_inputs_and_buffer_safety() -> None:
    with pytest.raises(ValueError):
        ac.Automaton([])
    with pytest.raises(ValueError):
        ac.Automaton([b"ok", b""])
    auto = ac.Automaton([b"ab", b"bc"])
    # Malformed CSR offsets must fail cleanly without crashing
    with pytest.raises(ValueError):
        auto.count_batch_buffers(b"abc", array("q", [0, 5]))
    with pytest.raises(ValueError):
        auto.count_batch_buffers(b"abc", array("q", [2, 1]))
    with pytest.raises(ValueError):
        auto.count_batch_buffers(b"abc", array("q", [0, 3]), out_counts=array("q", [0, 0]))
    # Negative n_states directly on native layer must fail cleanly
    assert ac._native.count_matches(b"abc", auto._next_table, auto._out_count, -1) == -1
    assert ac._native.count_matches(b"abc", array("q", [0]), auto._out_count, auto.n_states) == -1


def test_loop_template_end_to_end(tmp_path: Path) -> None:
    pac = shutil.which("pac")
    if pac is None:
        cand = Path(sys.executable).parent / "pac"
        if cand.is_file():
            pac = str(cand)
    if pac is None:
        pytest.skip("pac not found")
    template = PKG_ROOT / "loop-template" / "custom_batch.pa"
    ext = ".pyd" if sys.platform == "win32" else ".so"
    so_path = tmp_path / f"custom_batch{ext}"
    subprocess.run(
        [pac, "build", "--shared", "--mode", "prod", "-I", str(ac.pa_lib_dir()), str(template), "-o", str(so_path)],
        check=True,
    )
    spec = importlib.util.spec_from_file_location("custom_batch", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    auto = ac.Automaton([b"err", b"warn", b"fatal"])
    docs = [b"ok", b"err warn", b"fatal", b"err err fatal", b""]
    offsets = array("q", [0])
    corpus = bytearray()
    for d in docs:
        corpus.extend(d)
        offsets.append(len(corpus))
    out_idx = array("q", [0]) * len(docs)
    out_cnt = array("q", [0]) * len(docs)
    n_hits = mod.filter_matching_docs(
        corpus, offsets, auto._next_table, auto._out_count, auto.n_states, 2, out_idx, out_cnt
    )
    assert n_hits == 2
    assert list(out_idx[:n_hits]) == [1, 3]
    assert list(out_cnt[:n_hits]) == [2, 3]
