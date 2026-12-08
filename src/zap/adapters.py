"""Cross-agent adapters & setup generators for Zap across all major AI agents."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .lexicon import ZAP_LEGEND


def zap_rule_md() -> str:
    return (
        "# Zap (ZAP-1) — Lossless AI Language\n\n"
        f"{ZAP_LEGEND}\n\n"
        "- Packed inputs (`@ZAP1[...]`, `¤...`, or compacted prose) preserve 100% of user meaning, "
        "constraints, literals, code, numbers, and negations.\n"
        "- Use `zap` MCP tools (`pack`, `unpack`, `check`, `cmp`, `send`) when asked to compress, "
        "verify, or dispatch prompts.\n"
    )


def agent_cfgs(plugin_root: Path, proxy_url: str = "http://127.0.0.1:8787") -> dict[str, Any]:
    """Return ready-to-use Zap configs for all major AI agents."""
    server_script = str((plugin_root / "src" / "zap" / "mcp_server.py").resolve())
    src_dir = str((plugin_root / "src").resolve())

    mcp_entry = {
        "command": "python",
        "args": ["-u", server_script],
        "env": {"PYTHONPATH": src_dir, "PYTHONIOENCODING": "utf-8"},
    }

    return {
        "antigravity": {
            "plugin_dir": str(Path.home() / ".gemini" / "config" / "plugins" / "zap"),
            "description": "Native Antigravity plugin with MCP server, rules/AGENTS.md, SKILL.md, and PreToolUse hook.",
        },
        "claude_code": {
            "mcp_json": {"mcpServers": {"zap": mcp_entry}},
            "env": {"ANTHROPIC_BASE_URL": proxy_url},
            "rule_file": "CLAUDE.md",
            "rule_content": zap_rule_md(),
        },
        "claude_desktop": {
            "config_path_windows": "%APPDATA%\\Claude\\claude_desktop_config.json",
            "config_path_macos": "~/Library/Application Support/Claude/claude_desktop_config.json",
            "config": {"mcpServers": {"zap": mcp_entry}},
        },
        "cursor": {
            "mcp_json_path": ".cursor/mcp.json",
            "mcp_json": {"mcpServers": {"zap": mcp_entry}},
            "rule_path": ".cursor/rules/zap.mdc",
            "rule_content": "---\nalwaysApply: true\n---\n\n" + zap_rule_md(),
            "openai_base_url": f"{proxy_url}/v1",
        },
        "gemini_cli": {
            "settings_path": str(Path.home() / ".gemini" / "settings.json"),
            "mcp_config": {"mcpServers": {"zap": mcp_entry}},
            "env": {"GOOGLE_GEMINI_BASE_URL": proxy_url},
            "rule_file": "GEMINI.md",
            "rule_content": zap_rule_md(),
        },
        "openai_codex_and_sdk": {
            "env": {"OPENAI_BASE_URL": f"{proxy_url}/v1"},
            "python_snippet": (
                "from openai import OpenAI\n"
                f"client = OpenAI(base_url='{proxy_url}/v1', api_key='...')\n"
            ),
        },
        "windsurf_and_vscode": {"mcp_json": {"mcpServers": {"zap": mcp_entry}}},
    }


def install_agy(
    source_root: Path,
    target_dir: Path | None = None,
    remove_legacy: bool = True,
) -> Path:
    """Install Zap into ~/.gemini/config/plugins/zap (and clean up legacy prompt-compressor)."""
    plugins_dir = Path.home() / ".gemini" / "config" / "plugins"
    dest = target_dir or (plugins_dir / "zap")
    dest.mkdir(parents=True, exist_ok=True)

    if remove_legacy and target_dir is None:
        legacy = plugins_dir / "prompt-compressor"
        if legacy.exists():
            shutil.rmtree(legacy, ignore_errors=True)

    for fname in ("plugin.json", "mcp_config.json", "hooks.json", "README.md", "pyproject.toml"):
        src_file = source_root / fname
        if src_file.exists():
            shutil.copy2(src_file, dest / fname)

    for folder in ("assets", "rules", "skills", "src"):
        src_sub = source_root / folder
        dest_sub = dest / folder
        if dest_sub.exists():
            shutil.rmtree(dest_sub)
        if src_sub.exists():
            shutil.copytree(
                src_sub,
                dest_sub,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )

    return dest


def export_cfgs(
    plugin_root: Path,
    out_dir: Path,
    proxy_url: str = "http://127.0.0.1:8787",
) -> dict[str, str]:
    """Export ready-to-import Zap configs for Claude, Cursor, Gemini CLI, Windsurf, and Codex."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs = agent_cfgs(plugin_root=plugin_root, proxy_url=proxy_url)
    written: dict[str, str] = {}

    files = {
        "claude_mcp": (out_dir / "claude-mcp.json", json.dumps(cfgs["claude_code"]["mcp_json"], indent=2)),
        "cursor_mcp": (out_dir / "cursor-mcp.json", json.dumps(cfgs["cursor"]["mcp_json"], indent=2)),
        "cursor_rule": (out_dir / "cursor-zap.mdc", cfgs["cursor"]["rule_content"]),
        "gemini_cli_settings": (
            out_dir / "gemini-cli-settings.json",
            json.dumps(cfgs["gemini_cli"]["mcp_config"], indent=2),
        ),
        "agent_rule": (out_dir / "ZAP_RULE.md", zap_rule_md()),
    }
    for key, (path, content) in files.items():
        path.write_text(content, encoding="utf-8")
        written[key] = str(path)
    return written
