"""K10 TEST guard: every TEST read needs the frozen prespec; a generator added by addendum also needs its addendum.
Uses a temporary prespec directory, so the real files are never touched."""
import hashlib

import pytest

from mife.k10paper import kdata


def _write(d, stem, text):
    (d / f"{stem}.md").write_text(text)
    (d / f"{stem}.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + f"  {stem}.md\n")


@pytest.fixture
def prespec(tmp_path, monkeypatch):
    _write(tmp_path, "K10_TEST_PRESPEC", "frozen prespec\n")
    _write(tmp_path, "K10_TEST_PRESPEC_ADDENDUM_gemma9b", "addendum\n")
    monkeypatch.setattr(kdata, "PRESPEC", tmp_path)
    return tmp_path


def test_all_generators_pass_with_intact_files(prespec):
    for m in ("llama", "gemma2b", "gemma9b", None):
        kdata.check_test_model(m)


def test_addendum_change_blocks_only_its_generator(prespec):
    (prespec / "K10_TEST_PRESPEC_ADDENDUM_gemma9b.md").write_text("edited after hashing\n")
    kdata.check_test_model("llama")
    kdata.check_test_model("gemma2b")
    with pytest.raises(AssertionError, match="addendum for gemma9b changed"):
        kdata.check_test_model("gemma9b")


def test_missing_addendum_blocks_its_generator(prespec):
    (prespec / "K10_TEST_PRESPEC_ADDENDUM_gemma9b.md").unlink()
    with pytest.raises(AssertionError, match="no TEST addendum"):
        kdata.check_test_model("gemma9b")
    kdata.check_test_model("llama")


def test_prespec_change_blocks_everyone(prespec):
    (prespec / "K10_TEST_PRESPEC.md").write_text("edited\n")
    for m in ("llama", "gemma2b", "gemma9b"):
        with pytest.raises(AssertionError, match="TEST prespec changed"):
            kdata.check_test_model(m)
