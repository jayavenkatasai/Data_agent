import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datasets"))

import generate  # noqa: E402

from kp.common.settings import Settings  # noqa: E402
from kp.platform import Platform  # noqa: E402

_SAMPLE_ACME: Path | None = None


def sample_acme_db() -> Path:
    """The acme sample database, generated once per test run with the same seed `kp demo` uses. Tests must not
    read datasets/acme/acme_oltp.db: it is generated locally and kept out of git, so a fresh checkout (CI) lacks it."""
    global _SAMPLE_ACME
    if _SAMPLE_ACME is None:
        import tempfile

        path = Path(tempfile.mkdtemp(prefix="kp-acme-")) / "acme_oltp.db"
        generate.build_acme(path, random.Random(7))
        _SAMPLE_ACME = path
    return _SAMPLE_ACME


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    generate.build_acme(d / "acme.db", random.Random(7))
    generate.build_marketplace(d / "marketplace", random.Random(11))
    generate.build_docs(d / "docs")
    return d


def make_platform(state: Path) -> Platform:
    return Platform(Settings(state_dir=state, packs_dir=ROOT / "packs", llm_model="", embed_model=""))


@pytest.fixture(scope="session")
def demo(data_dir, tmp_path_factory):
    """A fully ingested workspace shared by the end-to-end tests."""
    p = make_platform(tmp_path_factory.mktemp("state"))
    p.create_workspace("demo")
    p.install_pack("demo", "commerce")
    p.add_source("demo", "acme", "sql", {"url": f"sqlite:///{data_dir / 'acme.db'}"})
    p.add_source("demo", "marketplace", "csv", {"path": str(data_dir / "marketplace")})
    p.add_source("demo", "policies", "documents", {"path": str(data_dir / "docs")})
    p.run("demo")
    return p


@pytest.fixture
def fresh(tmp_path):
    return make_platform(tmp_path)
