from __future__ import annotations

from mwm.paths import ensure_project_dirs


def test_project_directories_are_created_under_requested_root(tmp_path):
    dirs = ensure_project_dirs(tmp_path)
    assert dirs["raw"].is_relative_to(tmp_path)
    assert dirs["figures_paper"].exists()
    assert dirs["visual_checks"].exists()
