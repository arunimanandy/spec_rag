"""Minimal CLI entrypoint that exercises the agentic RAG pipeline.

Usage:
  python3 cli_frontend.py

Commands inside the REPL:
  :toggle   Toggle RAG on/off (same as the Gradio button)
  :quit     Exit
"""

from __future__ import annotations

from AgentController import AgentController


def main() -> None:
    controller = AgentController()

    print("CLI 3GPP Expert Agent")
    print("- Type a question and press Enter")
    print("- Commands: :toggle, :quit")

    while True:
        try:
            prompt = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return

        if not prompt:
            continue

        if prompt in {":quit", ":q", "quit", "exit"}:
            print("Exiting.")
            return

        if prompt == ":toggle":
            is_db = controller.toggleDatabase()
            print("RAG ENABLED CURRENTLY" if is_db else "RAG DISABLED CURRENTLY")
            continue

        try:
            answer, orig_docs, additional_docs = controller.runController(prompt)
        except Exception as exc:
            print(f"ERROR: {exc}")
            continue

        print("\nANSWER:\n")
        print(answer)


if __name__ == "__main__":
    main()
