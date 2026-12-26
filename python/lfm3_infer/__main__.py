# CLI module entry point invoking the streaming LFM3 chat runner.
from __future__ import annotations

import sys

from lfm3_infer.cli.run_chat_cli import run_chat_cli


def main() -> int:
    try:
        return int(run_chat_cli(sys.argv[1:]))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        sys.stderr.write(f"error: {exc}\n")
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
