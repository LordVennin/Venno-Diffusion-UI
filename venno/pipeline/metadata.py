"""Infotext (A1111-compatible "parameters" PNG chunk) and saving results."""

from __future__ import annotations

import datetime
import io
import json
import os

from PIL import Image, PngImagePlugin

from venno.version import VERSION as _VERSION

VERSION = f"venno {_VERSION}"  # the "Version" field of saved pictures


def infotext(prompt: str, negative: str, params: dict) -> str:
    def fmt(v):
        v = str(v)  # quoted like A1111 (a JSON string) when a comma, colon, newline or quote would break the line
        return json.dumps(v, ensure_ascii=False) if any(c in v for c in ',:\n"') else v

    lines = [prompt]
    if negative:
        lines.append(f"Negative prompt: {negative}")
    lines.append(", ".join(f"{k}: {fmt(v)}" for k, v in params.items() if v is not None and v != ""))
    return "\n".join(lines)


def with_lora_tags(prompt: str, loras: list[tuple[str, float]]) -> str:
    """LoRAs go into the infotext prompt as <lora:name:weight> tags, so pasted parameters bring them back."""
    tags = " ".join(f"<lora:{name}:{weight:g}>" for name, weight in loras if weight != 0)
    return f"{prompt.rstrip()} {tags}".strip() if tags else prompt


def png_bytes(image: Image.Image, info: str) -> bytes:
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", info)
    buf = io.BytesIO()
    image.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def outputs_root() -> str:
    from venno import config

    return config.outputs_path()


def save(image: Image.Image, info: str, mode: str, seed: int) -> str:
    """mode: txt2img / img2img → outputs/<mode>-images/<date>/; txt2img-grids → outputs/txt2img-grids/<date>/.
    Named by the date and time as Forge's [datetime] (20261205143012-<seed>.png); never overwrites a file."""
    from .filenames import write_new

    folder = os.path.join(outputs_root(), mode if mode.endswith("-grids") else f"{mode}-images", datetime.date.today().isoformat())
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("parameters", info)
    buf = io.BytesIO()
    image.save(buf, format="PNG", pnginfo=pnginfo)
    return write_new(folder, seed, buf.getvalue())
