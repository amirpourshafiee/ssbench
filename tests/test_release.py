"""The last check before an upload to PyPI, which cannot be undone."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("check_release", ROOT / "scripts/check_release.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
TAGS = ("manylinux_2_27_x86_64.manylinux_2_28_x86_64", "manylinux_2_26_aarch64.manylinux_2_28_aarch64", "macosx_11_0_arm64")
FILES = ["dashcv-1.2.0.tar.gz"] + [f"dashcv-1.2.0-cp{p}-cp{p}-{t}.whl" for p in R.PYTHONS for t in TAGS]
LOG = "# Changes\n\n## 1.2.0\n\nNew.\n"


def test_a_complete_set_passes():
    assert R.problems(FILES, "1.2.0", "v1.2.0", LOG) == [] == R.problems(FILES, "1.2.0", None, LOG)


@pytest.mark.parametrize("files, tag, log, word", [
    (FILES, "1.2.0", LOG, "tag"), (FILES, "v1.2.1", LOG, "tag"), (FILES, "v1.2.0", "## 1.2\n## 11.2.0\n", "CHANGELOG"), (FILES[1:], "v1.2.0", LOG, "source package"),
    (FILES[:-1], "v1.2.0", LOG, "Python 3.14 on Apple"), (FILES + ["notes.txt"], "v1.2.0", LOG, "unexpected"), (FILES + ["dashcv-1.2.0-py3-none-any.whl"], "v1.2.0", LOG, "unexpected"),
    ([f.replace("1.2.0", "1.1.0") for f in FILES], "v1.2.0", LOG, "0 files")])
def test_anything_else_is_refused(files, tag, log, word):
    assert any(word in p for p in R.problems(files, "1.2.0", tag, log))


def test_this_version_has_a_changelog_entry():
    assert not [p for p in R.problems([], R.version(), None, (ROOT / "CHANGELOG.md").read_text()) if "CHANGELOG" in p]


def test_the_checked_pythons_are_the_built_ones():
    built = (ROOT / "pyproject.toml").read_text()
    assert all(f'"cp{p}-*"' in built for p in R.PYTHONS) and built.count('-*"') == len(R.PYTHONS) + 0


def test_the_pypi_page_has_no_relative_links():
    import re

    links = re.findall(r"\]\((.+?)\)", (ROOT / "docs/pypi.md").read_text())
    assert links and all(x.startswith("https://") for x in links)
