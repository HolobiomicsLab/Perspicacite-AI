"""Render ``docs/reference/cli.md`` by walking the ``perspicacite`` click group."""

from __future__ import annotations

import enum
import inspect
from typing import Any

import click
from schema_text import cell, code

PROG = "perspicacite"

try:  # click >= 8.2 marks "no default" with a sentinel
    from click._utils import UNSET as _UNSET  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - older click
    _UNSET = object()


def _help_markdown(text: str | None) -> list[str]:
    """Click help text as Markdown; ``\\b`` paragraphs keep their line breaks."""
    if not text:
        return []
    text = inspect.cleandoc(text)
    # click truncates help at a \f marker.
    text = text.split("\f", 1)[0]
    out: list[str] = []
    for para in text.split("\n\n"):
        lines = para.splitlines()
        if lines and lines[0].strip() == "\b":
            body = "\n".join(lines[1:]).rstrip()
            if body:
                out += ["```text", body, "```", ""]
            continue
        if any(line.startswith(("    ", "\t")) for line in lines):
            out += ["```text", para.rstrip(), "```", ""]
            continue
        out += [" ".join(line.strip() for line in lines), ""]
    return out


def _type_name(param: click.Parameter) -> str:
    t = param.type
    if isinstance(t, click.Choice):
        return " or ".join(str(c) for c in t.choices)
    if getattr(param, "is_flag", False) and not getattr(param, "count", False):
        return "flag"
    name = getattr(t, "name", None) or type(t).__name__
    return str(name).lower()


def _default(param: click.Parameter) -> str:
    value: Any = param.default
    if value is _UNSET or value is None:
        # A boolean flag left unset is off. Click < 8.3 reports False here,
        # later releases the sentinel; render both the same so the page does
        # not depend on the installed click.
        if getattr(param, "is_bool_flag", False):
            return code("false")
        return "—"
    if callable(value):
        return "computed at run time"
    if isinstance(value, enum.Enum):
        value = value.value
    if isinstance(value, (list, tuple)):
        if not value:
            return "—"
        return ", ".join(code(v) for v in value)
    if getattr(param, "is_flag", False) and isinstance(value, bool):
        return code(str(value).lower())
    return code(value)


def _option_label(param: click.Option) -> str:
    names = sorted(param.opts, key=lambda o: (not o.startswith("--"), o))
    label = ", ".join(code(n) for n in names)
    if param.secondary_opts:
        label += " / " + ", ".join(code(n) for n in param.secondary_opts)
    return label


def _command_section(
    cmd: click.Command, path: list[str], parent: click.Context | None
) -> list[str]:
    ctx = click.Context(cmd, info_name=path[-1], parent=parent)
    level = "#" * min(2 + len(path) - 2, 4) if len(path) > 1 else "##"
    out = [f"{level} `{' '.join(path[1:])}`", ""]
    usage = cmd.get_usage(ctx).replace("Usage: ", "", 1)
    out += ["```text", usage, "```", ""]
    out += _help_markdown(cmd.help)
    if cmd.deprecated:
        out += ['!!! warning "Deprecated"', "    This command is deprecated.", ""]

    arguments = [p for p in cmd.params if isinstance(p, click.Argument)]
    options = [p for p in cmd.params if isinstance(p, click.Option) and not p.hidden]
    if arguments:
        out += ["| Argument | Type | Required |", "|---|---|---|"]
        for arg in arguments:
            nargs = " (repeatable)" if arg.nargs == -1 else ""
            out.append(
                f"| {code(arg.human_readable_name)} | {cell(_type_name(arg))}{nargs} "
                f"| {'yes' if arg.required else 'no'} |"
            )
        out.append("")
    if options:
        out += ["| Option | Type | Default | Description |", "|---|---|---|---|"]
        for opt in options:
            typ = _type_name(opt) + (" (repeatable)" if opt.multiple else "")
            req = "required" if opt.required else _default(opt)
            out.append(
                f"| {_option_label(opt)} | {cell(typ)} | {cell(req)} | {cell(opt.help or '')} |"
            )
        out.append("")

    if isinstance(cmd, click.Group):
        for name in sorted(cmd.commands):
            sub = cmd.commands[name]
            if not sub.hidden:
                out += _command_section(sub, [*path, name], ctx)
    return out


def command_names() -> list[str]:
    """Every visible command path below the root group, space-joined."""
    from perspicacite.cli import cli

    names: list[str] = []

    def walk(group: click.Group, prefix: list[str]) -> None:
        for name in sorted(group.commands):
            sub = group.commands[name]
            if sub.hidden:
                continue
            names.append(" ".join([*prefix, name]))
            if isinstance(sub, click.Group):
                walk(sub, [*prefix, name])

    walk(cli, [])
    return names


def render() -> str:
    from perspicacite.cli import cli

    root = click.Context(cli, info_name=PROG)
    commands = [n for n in sorted(cli.commands) if not cli.commands[n].hidden]
    out = [
        "# Command-line interface",
        "",
        f"The `{PROG}` command has {len(commands)} subcommands. This page is generated "
        "from the click command group, so every command, option and default matches "
        "the code of this release. `perspicacite <command> --help` prints the same text.",
        "",
        "```text",
        cli.get_usage(root).replace("Usage: ", "", 1),
        "```",
        "",
    ]
    out += _help_markdown(cli.help)
    globals_ = [p for p in cli.params if isinstance(p, click.Option) and not p.hidden]
    if globals_:
        out += [
            "Global options go before the subcommand:",
            "",
            "| Option | Type | Default | Description |",
            "|---|---|---|---|",
        ]
        for opt in globals_:
            out.append(
                f"| {_option_label(opt)} | {cell(_type_name(opt))} | {cell(_default(opt))} "
                f"| {cell(opt.help or '')} |"
            )
        out.append("")
    out += ["## Commands", "", "| Command | Summary |", "|---|---|"]
    for name in commands:
        summary = cli.commands[name].get_short_help_str(limit=120)
        out.append(f"| [`{name}`](#{name}) | {cell(summary)} |")
    out.append("")
    for name in commands:
        out += _command_section(cli.commands[name], [PROG, name], root)
    return "\n".join(out)
