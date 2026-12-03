import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[3]


@pytest.fixture(scope="session")
def fixture_dir(tmp_path_factory):
    """A synthetic model, train and holdout traces and a hardware profile."""
    out = tmp_path_factory.mktemp("fixture")
    subprocess.run(
        ["cargo", "run", "-q", "-p", "hotset-synth", "--example", "python_fixture", "--", str(out)],
        cwd=ROOT,
        check=True,
    )
    return out
