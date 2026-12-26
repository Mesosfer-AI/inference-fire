# Flush pending asynchronous work on a Fire execution device before timing or host reads.
from __future__ import annotations

import fire


def synchronize_device(device: str) -> None:
    fire.synchronize(str(device))
