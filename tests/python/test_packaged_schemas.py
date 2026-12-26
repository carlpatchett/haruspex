import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_SCHEMAS_DIR = REPO_ROOT / "shared" / "schemas"
BUNDLED_SCHEMAS_DIR = REPO_ROOT / "shared" / "python" / "haruspex_shared" / "schemas"
EXPECTED_SCHEMAS = (
    "event_schema.json",
    "hydrated_event_schema.json",
    "prediction_schema.json",
    "backtest_schema.json",
)


def test_bundled_schemas_match_shared_schemas_byte_for_byte():
    assert BUNDLED_SCHEMAS_DIR.is_dir(), "haruspex_shared/schemas package directory must exist"
    for name in EXPECTED_SCHEMAS:
        src = SHARED_SCHEMAS_DIR / name
        dst = BUNDLED_SCHEMAS_DIR / name
        assert src.exists(), f"Missing canonical schema {src}"
        assert dst.exists(), f"Missing bundled schema {dst}"
        assert dst.read_bytes() == src.read_bytes(), f"Bundled schema {name} drifted from shared/schemas/{name}"


def test_non_editable_target_install_loads_all_schemas_outside_repo(tmp_path: Path):
    # Simulate a non-editable wheel install into site-packages with no ../../schemas directory
    site_pkgs = tmp_path / "site_pkgs"
    shutil.copytree(
        REPO_ROOT / "shared" / "python" / "haruspex_shared",
        site_pkgs / "haruspex_shared",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = str(site_pkgs)
    code = (
        "from haruspex_shared.models import _load_schema; "
        f"names = {EXPECTED_SCHEMAS!r}; "
        "schemas = [(_load_schema(n), n) for n in names]; "
        "assert all(isinstance(s, dict) and '$schema' in s for s, _ in schemas); "
        "print('LOADED', len(schemas))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Schema load failed outside repo:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "LOADED 4" in proc.stdout
