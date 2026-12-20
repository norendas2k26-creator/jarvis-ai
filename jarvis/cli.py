"""CLI entrypoint for launching the JARVIS server or interactive terminal chat."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

import uvicorn

from jarvis.agent import JarvisAgent
from jarvis.config import load_settings
from jarvis.memory import MemoryStore
from jarvis.server import create_app


async def _run_cli_chat() -> None:
    settings = load_settings()
    memory = MemoryStore(settings.db_path)
    agent = JarvisAgent(settings=settings, memory=memory)

    async def confirm_cli(_req_id: str, tool_name: str, args: dict) -> bool:
        ans = input(f"\n[APPROVAL REQUIRED] Run '{tool_name}' with {args}? [y/N]: ").strip().lower()
        return ans in {"y", "yes"}

    print("JARVIS Terminal Mode online. Type 'exit' or 'quit' to stop.\n")
    try:
        while True:
            try:
                user_text = input("You > ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                break
            result = await agent.run_turn(user_text=user_text, confirm_fn=confirm_cli)
            print(f"\nJARVIS > {result['text']}\n")
    finally:
        memory.close()


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(prog="jarvis", description="JARVIS Personal AI Agent")
    sub = parser.add_subparsers(dest="command")

    serve_parser = sub.add_parser("serve", help="Start the JARVIS Web HUD & Voice server")
    serve_parser.add_argument("--host", default=None, help="Bind host")
    serve_parser.add_argument("--port", type=int, default=None, help="Bind port")

    sub.add_parser("chat", help="Run interactive terminal chat")

    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "chat":
        asyncio.run(_run_cli_chat())
        return

    host = getattr(args, "host", None) or settings.jarvis_host
    port = getattr(args, "port", None) or settings.jarvis_port
    app = create_app(settings=settings)
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main(sys.argv[1:])
