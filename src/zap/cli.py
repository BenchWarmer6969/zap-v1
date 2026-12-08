"""Command-line interface for Zap."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from zap.adapters import agent_cfgs, export_cfgs, install_agy  # noqa: E402
from zap.codec import check, cmp, pack, unpack  # noqa: E402
from zap.dispatcher import send  # noqa: E402
from zap.proxy import main as proxy_main  # noqa: E402


def _read_in(text_arg: str | None, file_arg: str | None) -> str:
    if text_arg is not None:
        return text_arg
    if file_arg is not None:
        return Path(file_arg).read_text(encoding="utf-8")
    return sys.stdin.read()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="zap", description="Zap lossless AI prompt compressor.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Compress text.")
    p_pack.add_argument("--text", help="Input text.")
    p_pack.add_argument("--file", help="Path to input file.")
    p_pack.add_argument(
        "--mode",
        choices=["auto", "exact", "uni", "ail", "short", "sem", "ultra", "raw"],
        default="auto",
    )
    p_pack.add_argument("--json", action="store_true", help="Output JSON report.")

    p_unpack = sub.add_parser("unpack", help="Decode packed text back to original.")
    p_unpack.add_argument("--text", help="Packed text.")
    p_unpack.add_argument("--file", help="Path to packed file.")
    p_unpack.add_argument("--json", action="store_true", help="Output JSON report.")

    p_chk = sub.add_parser("check", help="Verify exact SHA-256 byte-for-byte round-trip.")
    p_chk.add_argument("--text", help="Original text.")
    p_chk.add_argument("--file", help="Path to original file.")
    p_chk.add_argument("--mode", choices=["exact", "uni", "ail", "short"], default="exact")

    p_cmp = sub.add_parser("cmp", help="Compare all compression modes side-by-side.")
    p_cmp.add_argument("--text", help="Input text.")
    p_cmp.add_argument("--file", help="Path to input file.")

    p_send = sub.add_parser("send", help="Pack text first, then send to an AI agent.")
    p_send.add_argument("--text", help="Original text.")
    p_send.add_argument("--file", help="Path to input file.")
    p_send.add_argument(
        "--target",
        choices=[
            "dry_run",
            "antigravity",
            "openai",
            "anthropic",
            "claude",
            "gemini",
            "ollama",
            "openrouter",
            "codex",
            "cursor",
        ],
        default="dry_run",
    )
    p_send.add_argument(
        "--mode",
        choices=["auto", "exact", "uni", "ail", "short", "sem", "ultra"],
        default="auto",
    )
    p_send.add_argument("--model", help="Target model name.")
    p_send.add_argument("--base-url", help="Override API base URL.")

    p_proxy = sub.add_parser("proxy", help="Start background HTTP compression proxy.")
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=8787)
    p_proxy.add_argument(
        "--mode",
        choices=["auto", "exact", "uni", "ail", "short", "sem", "ultra"],
        default="auto",
    )

    p_inst = sub.add_parser("install", help="Install Zap plugin into ~/.gemini/config/plugins/zap.")
    p_inst.add_argument("--target", help="Custom plugin target directory.")

    p_cfgs = sub.add_parser("cfgs", help="Print or export configs for all major AI agents.")
    p_cfgs.add_argument("--export-dir", help="Optional directory to write config files.")
    p_cfgs.add_argument("--proxy-url", default="http://127.0.0.1:8787")

    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]

    if args.cmd == "pack":
        res = pack(_read_in(args.text, args.file), mode=args.mode)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False) if args.json else res.out, end="" if not args.json else "\n")
        return 0

    if args.cmd == "unpack":
        res = unpack(_read_in(args.text, args.file))
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False) if args.json else res.out, end="" if not args.json else "\n")
        return 0

    if args.cmd == "check":
        res = check(_read_in(args.text, args.file), mode=args.mode)
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0 if res.ok else 1

    if args.cmd == "cmp":
        print(json.dumps(cmp(_read_in(args.text, args.file)), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "send":
        res = send(
            text=_read_in(args.text, args.file),
            target=args.target,
            mode=args.mode,
            model=args.model,
            base_url=args.base_url,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "proxy":
        return proxy_main(["--host", args.host, "--port", str(args.port), "--mode", args.mode])

    if args.cmd == "install":
        dest = install_agy(source_root=root, target_dir=Path(args.target) if args.target else None)
        print(json.dumps({"installed": str(dest)}, indent=2))
        return 0

    if args.cmd == "cfgs":
        if args.export_dir:
            print(json.dumps(export_cfgs(plugin_root=root, out_dir=Path(args.export_dir), proxy_url=args.proxy_url), indent=2))
        else:
            print(json.dumps(agent_cfgs(plugin_root=root, proxy_url=args.proxy_url), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
