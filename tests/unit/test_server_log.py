"""Only a server keeps a log file.

The file was opened when the web module was imported, so every command made a ``logs`` folder
where it was run, and wrote each line twice.
"""

from __future__ import annotations

import io
import logging
import subprocess
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING

from perspicacite.web.app import keep_server_log

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@contextmanager
def _root_logger(*handlers: logging.Handler) -> Iterator[logging.Logger]:
    """The root logger with these handlers only, put back as it was."""
    root = logging.getLogger()
    level, before = root.level, root.handlers
    root.handlers = list(handlers)
    try:
        yield root
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers = before
        root.setLevel(level)


def test_importing_the_application_writes_nothing(tmp_path: Path) -> None:
    code = "import logging, perspicacite.web.state; print(len(logging.getLogger().handlers))"
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert done.stdout.split()[-1] == "0"
    assert list(tmp_path.iterdir()) == []


def test_a_server_writes_each_line_once_on_the_screen_and_in_its_file(tmp_path: Path) -> None:
    screen = io.StringIO()
    with _root_logger(logging.StreamHandler(screen)) as root:  # what the command line has set
        root.setLevel(logging.DEBUG)
        keep_server_log(tmp_path / "logs")
        keep_server_log(tmp_path / "logs")
        root.info("one line")
        assert root.level == logging.DEBUG
    (log,) = (tmp_path / "logs").iterdir()
    assert (screen.getvalue().count("one line"), log.read_text().count("one line")) == (1, 1)


def test_a_server_started_without_the_command_line_shows_its_log(tmp_path: Path) -> None:
    with _root_logger() as root:
        keep_server_log(tmp_path / "logs")
        assert len(root.handlers) == 2
        assert root.level == logging.INFO
