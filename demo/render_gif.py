#!/usr/bin/env python3
"""Render demo/demo.gif by animating the real TraceTape terminal output.

No vhs / asciinema available in this environment, so we render an animated GIF
directly with Pillow (Cascadia Mono / DejaVuSansMono fallback). The text is the
verbatim output of ``tt record`` / ``tt replay`` / ``tt diff``.

    python demo/render_gif.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent / "demo.gif"

W, H = 940, 540
BG = (13, 17, 23)
BAR = (30, 34, 42)
FG = (201, 209, 217)
MUTED = (139, 148, 158)
BLUE = (121, 192, 255)
GREEN = (63, 185, 80)
CYAN = (86, 211, 221)
RED = (248, 81, 73)
YELLOW = (227, 179, 65)
DOT_R, DOT_Y, DOT_G = (255, 95, 86), (255, 189, 46), (39, 201, 63)

MX, TOP = 26, 56
LINE_H = 22

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    r"C:\Windows\Fonts\CascadiaCode.ttf",
    r"C:\Windows\Fonts\DejaVuSansMono_0.ttf",
    r"C:\Windows\Fonts\consola.ttf",
]


def _load(size: int) -> ImageFont.FreeTypeFont:
    for p in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT = _load(16)


def color_for(line: str):
    if line.startswith("$ "):
        return BLUE
    if "LIVE" in line:
        return GREEN
    if "REPLAY" in line:
        return CYAN
    if "FORK" in line:
        return CYAN
    if "ANSWER" in line:
        return MUTED
    if (
        line.startswith("\u2713")
        or line.endswith("PASS")
        or "matched" in line
        or "fork created" in line
    ):
        return GREEN
    if line.startswith("\u2717") or "FAIL" in line:
        return RED
    if "\u2260" in line:  # ≠
        return RED
    if line.startswith(
        ("TraceTape record", "TraceTape fork", "Agent behavior diff", "FIRST OBSERVED", "\u2500")
    ):
        return YELLOW
    if line.startswith(("A (", "B (")):
        return FG
    if line.startswith(
        (
            "A:",
            "B:",
            "type:",
            "downstream",
            "outcome",
            "Aligned",
            "upstream",
            "  upstream",
            "  parent",
            "  prefix",
            "  live suffix",
        )
    ):
        return MUTED
    if line.startswith("   #") or line.startswith("  #"):
        return MUTED
    if line.strip().startswith("#") or "Name" in line and "Duration" in line:
        return MUTED
    if "=" in line and line.strip().endswith("="):
        return GREEN
    return FG


def text_w(draw: ImageDraw.ImageDraw, s: str) -> int:
    return draw.textlength(s, font=FONT)


def draw_frame(lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # title bar
    d.rectangle((0, 0, W, 36), fill=BAR)
    for i, c in enumerate((DOT_R, DOT_Y, DOT_G)):
        d.ellipse((16 + i * 22, 12, 30 + i * 22, 26), fill=c)
    title = "TraceTape"
    tw = text_w(d, title)
    d.text(((W - tw) / 2, 10), title, fill=MUTED, font=FONT)

    y = TOP
    for line in lines:
        if line == "":
            y += LINE_H // 2
            continue
        d.text((MX, y), line, fill=color_for(line), font=FONT)
        y += LINE_H
    return img


SCENES: list[list[str]] = [
    [
        "$ tt record demo -- python examples/simple_agent.py",
        "\u25cf tool search                       LIVE",
        "\u25cf tool read_file                    LIVE",
        "ANSWER: result for cache eviction policy || contents of src/cache.py",
        "TraceTape record \u2192 demo",
        "\u2713 recorded 2 span(s)  ->  .tracetape/runs/demo",
    ],
    [
        "$ tt replay demo -- python examples/simple_agent.py",
        "\u21bb tool search                       REPLAY",
        "\u21bb tool read_file                    REPLAY",
        "ANSWER: result for cache eviction policy || contents of src/cache.py",
        "\u2713 2/2 interactions matched",
        "  upstream calls: 0",
        "  PASS",
    ],
    [
        "$ tt diff v1 v2",
        "Agent behavior diff",
        "A (v1)  commit 94be711    PASS",
        "B (v2)  commit c71602a    FAIL",
        "Aligned spans: 2 / 2",
        "   1  tool  search                   =",
        "   2  tool  read_file                \u2260",
        "FIRST OBSERVED DIVERGENCE",
        "span #2  tool.read_file",
        "A:  input.path = src/cache.py",
        "B:  input.path = src/cache_utils.py",
        "type:       INPUT_DIVERGENCE",
        "outcome:    PASS \u2192 FAIL",
    ],
    [
        "$ tt fork demo --at 2 --replace-output fix.json -- python examples/simple_agent.py",
        "\u21bb tool search                       REPLAY",
        "\u21c4 tool read_file                    FORK",
        "ANSWER: result for cache eviction policy || contents of src/cache_FIXED.py",
        "TraceTape fork demo --at 2  [observation replace]",
        "\u2713 fork created: demo_fork1",
        "  parent: demo",
        "  prefix replayed: 1   live suffix: 1",
        "  outcome: PASS",
    ],
]


def _raw_snapshots():
    """Yield (lines, duration_ms) frames, possibly with consecutive duplicates."""
    for si, scene in enumerate(SCENES):
        if si > 0:
            for _ in range(6):  # brief clear between scenes
                yield [], 60
        cmd = scene[0]
        out = scene[1:]
        # type the command ~3 chars per frame
        for i in range(0, len(cmd) + 1, 3):
            yield [cmd[:i]], 35
        yield [cmd], 220
        # reveal output one line at a time
        for k in range(1, len(out) + 1):
            yield [cmd, *out[:k]], 190
        # hold the full scene
        for _ in range(14):
            yield [cmd, *out], 90
    # final hold
    for _ in range(12):
        yield [], 80


def snapshots():
    """Coalesce consecutive identical frames into one long-duration frame.

    GIF stores delay in centiseconds and encoders drop identical neighbors;
    merging them here (summing their durations) makes holds actually hold.
    """
    coalesced: list[tuple[list[str], int]] = []
    for lines, dur in _raw_snapshots():
        if coalesced and coalesced[-1][0] == lines:
            coalesced[-1] = (lines, coalesced[-1][1] + dur)
        else:
            coalesced.append((lines, dur))
    return coalesced


def main() -> int:
    frames = []
    durations = []
    for lines, dur in snapshots():
        frames.append(draw_frame(lines))
        durations.append(dur)
    frames[0].save(
        OUT,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )
    size_kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT}  ({len(frames)} frames, {size_kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
