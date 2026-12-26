"""An installed package must hold its web page: there is no repository around it."""

import importlib
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# ``perspicacite.web`` exports the application under the same name as this module.
web_app = importlib.import_module("perspicacite.web.app")


def test_the_wheel_takes_the_web_page():
    with (REPO_ROOT / "pyproject.toml").open("rb") as file:
        wheel = tomllib.load(file)["tool"]["hatch"]["build"]["targets"]["wheel"]
    folders = {name: f"perspicacite/web/{name}" for name in ("static", "templates")}
    assert wheel["force-include"] == folders


def test_the_copy_inside_the_package_is_used_first(monkeypatch, tmp_path):
    (tmp_path / "static").mkdir()
    monkeypatch.setattr(web_app, "__file__", str(tmp_path / "app.py"))
    assert web_app._web_folder("static") == tmp_path / "static"


def test_a_checkout_uses_the_folders_of_the_repository():
    for name in ("static", "templates"):
        assert web_app._web_folder(name) == REPO_ROOT / name
