"""File names of saved pictures, shared by Venno and Venno MOSS: the date and time the way Forge's [datetime]
file name pattern writes it (20261205143012), then the seed (or the upscaler), e.g. 20261205143012-1234567.png.

A name is never reused: the file is created exclusively, and when two pictures are saved in the same second
with the same seed (grid cells, a batch, two programs writing the same folder) the later ones get -1, -2, …
No file is ever overwritten.
"""

from __future__ import annotations

import datetime
import os
import re
from typing import Optional

DATETIME = "%Y%m%d%H%M%S"  # Forge's default for [datetime]


def stem(label: object, now: Optional[datetime.datetime] = None) -> str:
    """'20261205143012-<label>' (just the date and time when the label is empty)."""
    label = re.sub(r"[^\w.-]+", "_", str(label)).strip("._")[:60] if label is not None else ""
    stamp = (now or datetime.datetime.now()).strftime(DATETIME)
    return f"{stamp}-{label}" if label else stamp


def write_new(folder: str, label: object, data: bytes, ext: str = ".png", now: Optional[datetime.datetime] = None) -> str:
    """Write `data` to a new file in `folder` (created if needed) named by the date and time; returns its path."""
    os.makedirs(folder, exist_ok=True)
    base = stem(label, now)
    for n in range(10000):
        path = os.path.join(folder, f"{base}{f'-{n}' if n else ''}{ext}")
        try:
            with open(path, "xb") as f:  # fails when the name is taken, also by another program at the same moment
                f.write(data)
            return path
        except FileExistsError:
            continue
    raise OSError(f"No free file name for {base}{ext} in {folder}")
