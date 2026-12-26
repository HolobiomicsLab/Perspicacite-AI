"""The version is written in several files. All must agree with the package."""

import json
import re
import tomllib
from pathlib import Path

import pytest
import yaml

import perspicacite

ROOT = Path(__file__).resolve().parents[2]
VERSION = perspicacite.__version__


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_the_package_the_citation_and_the_archive_give_one_version():
    assert tomllib.loads(_read("pyproject.toml"))["project"]["version"] == VERSION
    assert yaml.safe_load(_read("CITATION.cff"))["version"] == VERSION
    assert json.loads(_read(".zenodo.json"))["version"] == VERSION


@pytest.mark.parametrize("guide", ["INSTALL_AGENT.md", "docs/start/installation.md"])
def test_the_install_guides_expect_the_version_that_the_package_prints(guide):
    assert set(re.findall(r"Perspicacité v(\d[\d.]*\d)", _read(guide))) == {VERSION}


def test_the_readme_and_the_changelog_name_this_version():
    assert f"at version {VERSION} " in _read("README.md")
    assert f"## [{VERSION}] - " in _read("CHANGELOG.md")


def test_the_citation_gives_the_doi_of_no_other_version():
    """A DOI is reserved on Zenodo for each release. The one of the last release is not reused."""
    described = [i["description"] for i in yaml.safe_load(_read("CITATION.cff"))["identifiers"]]
    versions = [d.removeprefix("Version ") for d in described if d.startswith("Version ")]
    assert set(versions) <= {VERSION}
