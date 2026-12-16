"""A run of one built-in command builds only that command's parser group (``main._CLI_GROUPS``);
it must parse exactly as the full tree does, or startup is faster but wrong."""

from __future__ import annotations

import pytest

from hermes_cli import main
from hermes_cli._parser import build_top_level_parser, parse_cli_args, parse_one_group


def _names_registered(attach) -> set[str]:
    parser, subparsers, _ = build_top_level_parser()
    before = set(subparsers.choices)
    attach(subparsers, parser)
    return set(subparsers.choices) - before


def test_each_group_declares_the_top_level_names_it_registers():
    for names, attach in main._CLI_GROUPS:
        if names:
            assert _names_registered(attach) == set(names), names


def _outcome(parser, subparsers, argv):
    """The parse's result, comparable across two builds of the same tree."""
    import argparse

    try:
        namespace = vars(parse_cli_args(parser, subparsers, argv))
    except (SystemExit, argparse.ArgumentError) as exc:
        return type(exc).__name__, str(exc)
    return {k: v.format_help() if isinstance(v, argparse.ArgumentParser)
            else getattr(v, "__qualname__", v) if callable(v) else v for k, v in namespace.items()}


@pytest.mark.parametrize("command", sorted(main._LONE_GROUP_COMMANDS))
def test_a_lone_group_parses_and_helps_like_the_full_tree(command, capsys):
    full_parser, full_sub = main._build_cli_parser()
    lone_parser, lone_sub = main._build_cli_parser(command)

    assert lone_sub.choices[command].format_help() == full_sub.choices[command].format_help()
    full = _outcome(full_parser, full_sub, [command])
    full_output = capsys.readouterr()
    assert _outcome(lone_parser, lone_sub, [command]) == full
    assert capsys.readouterr() == full_output


def test_a_lone_parse_that_fails_says_nothing_and_defers_to_the_full_tree(capsys):
    parser, subparsers = main._build_cli_parser("config")

    assert parse_one_group(lambda: parse_cli_args(parser, subparsers, ["config", "--no-such-flag"])) is None
    assert capsys.readouterr() == ("", "")


def test_building_the_whole_tree_loads_no_handler_module(tmp_path):
    """Bare ``hermes``, ``hermes --help`` and any run with a leading flag build every group, so a
    builder that imports its handlers' module (and with it rich, the kanban kernel, the LSP manager,
    an HTTP client) costs every one of those starts. Handlers load when they run."""
    import os
    import subprocess
    import sys

    handler_side = (
        "agent.lsp.manager", "agent.skill_commands", "asyncio", "hermes_cli.fallback_cmd",
        "hermes_cli.kanban_db", "hermes_cli.moa_cmd", "hermes_cli.onepassword_secrets_cli",
        "hermes_cli.peer_cmd", "hermes_cli.projects_db", "hermes_cli.proxy_cli",
        "hermes_cli.release_channels", "hermes_cli.secrets_cli", "http.client", "persistence",
        "rich.console", "webbrowser",
    )
    code = ("import sys\nfrom hermes_cli import main\nmain._build_cli_parser(None)\n"
            f"print(sorted(m for m in {handler_side!r} if m in sys.modules))")
    env = {**os.environ, "HERMES_HOME": str(tmp_path / "home")}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60,
                            check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize("argv", [
    [], ["--tui"], ["--tui", "-r", "abc"], ["--tui", "-c"], ["--cli", "-c", "my session"], ["chat", "--tui", "-q", "hi"],
    ["-m", "x", "--provider", "y", "chat"], ["--yolo", "--tui"], ["--version"], ["-z", "do it"],
    ["chat", "--no-such-flag"], ["--no-such-flag"],
])
def test_a_chat_only_parse_matches_the_whole_tree(argv, monkeypatch, capsys):
    """A TUI launch (or chat flags the fast chat path does not take) parses against a tree holding
    only ``chat``; what stands must be what the whole tree gives, and anything else falls back."""
    from hermes_cli._parser import parse_chat_only

    monkeypatch.setattr("sys.argv", ["hermes", *argv])
    assert main._parses_as_chat_only(argv)
    full_parser, full_sub = main._build_cli_parser()
    full = _outcome(full_parser, full_sub, argv)
    full_output = capsys.readouterr()
    chat_parser, chat_sub = main._build_cli_parser("chat")
    assert set(chat_sub.choices) == {"chat"}

    args = parse_chat_only(lambda: parse_cli_args(chat_parser, chat_sub, argv))
    if args is None:
        assert isinstance(full, tuple) or full.get("command") not in (None, "chat")  # the whole tree decides
        assert capsys.readouterr() == ("", "")
    else:
        assert _outcome(chat_parser, chat_sub, argv) == full
        assert capsys.readouterr() == full_output


@pytest.mark.parametrize("argv", [["--help"], ["chat", "-h"], ["-c", "model"], ["--tui", "gateway", "run"], ["frobnicate"]])
def test_runs_that_need_the_whole_tree_never_parse_chat_only(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["hermes", *argv])
    assert not main._parses_as_chat_only(argv)


def test_speculative_parse_skips_unknown_command_hint_lookup(monkeypatch):
    """Speculative partial parses discard non-zero SystemExit stderr and re-parse on the full tree;
    they must not run catalog install-hint lookups only to throw the message away."""
    from hermes_cli import _parser as parser_mod

    hint_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(parser_mod, "_plugin_command_install_hint", lambda prog, val: hint_calls.append((prog, val)))

    chat_parser, chat_sub = main._build_cli_parser("chat")
    assert parser_mod.parse_chat_only(lambda: parse_cli_args(chat_parser, chat_sub, ["-m", "x", "bogus"])) is None
    assert hint_calls == []


@pytest.mark.parametrize("token", ["--help", "nonexistent-cmd"])
def test_top_level_diagnostics_need_only_command_registrations(token, monkeypatch, capsys):
    """Help and spelling hints must survive a broken nested command builder."""
    import sys

    monkeypatch.setattr(sys, "argv", ["hermes", token])
    monkeypatch.setattr(main, "_register_plugin_cli_commands", lambda sp: None)
    parser, subparsers = main._build_cli_parser()
    with pytest.raises(SystemExit) as expected:
        parse_cli_args(parser, subparsers, [token])
    output = capsys.readouterr()

    from hermes_cli._parser import HermesArgumentParser

    original = HermesArgumentParser.add_subparsers

    def guarded(self, **kwargs):
        if self.prog == "hermes config":
            pytest.fail("top-level diagnostics built config's nested arguments")
        return original(self, **kwargs)

    monkeypatch.setattr(HermesArgumentParser, "add_subparsers", guarded)
    with pytest.raises(SystemExit) as actual:
        main._parse_cli_argv()
    assert actual.value.code == expected.value.code
    assert capsys.readouterr() == output


def test_command_index_registers_exact_same_choices_and_help_rows_as_full_tree(monkeypatch):
    """Index-only construction must register every top-level choice and help row the full tree does."""
    monkeypatch.setattr(main, "_register_plugin_cli_commands", lambda sp: None)
    _, full_sub = main._build_cli_parser()
    _, index_sub = main._build_cli_parser(index_only=True)
    assert set(index_sub.choices) == set(full_sub.choices)
    full_rows = [(a.dest, a.help) for a in full_sub._choices_actions]
    index_rows = [(a.dest, a.help) for a in index_sub._choices_actions]
    assert index_rows == full_rows
