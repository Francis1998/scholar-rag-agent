"""Illustrate an executed PRISMA flow demo: four transcript panels, then its rendered SVG.

The four text frames reuse the existing Pillow renderer. The last two frames show the
demo's own standalone SVG as rasterized by a real browser, split between the screening
and full-text rows so the text stays legible, for example:

    "Google Chrome" --headless=new --force-device-scale-factor=2 --window-size=1000,<height>
        --screenshot=diagram.png file:///<output-dir>/prisma-flow-overrides.svg
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from PIL import Image, ImageDraw, ImageFont, ImageSequence

from scripts.create_evidence_gif import _draw_text, render_panels
from scripts.demo_prisma_flow import PANEL_TITLES

BANNER = "SCHOLAR RAG / PRISMA 2020 FLOW DIAGRAM"
SIZE = (1120, 540)
FRAMES = 6
DIAGRAM_TITLES = (
    "5. The rendered SVG: identification and screening",
    "6. The rendered SVG: full-text boxes and inclusion",
)
_SVG = "{http://www.w3.org/2000/svg}"
_PANEL = "#1e293b"


def _split(svg_path: Path) -> float:
    """Where to cut the raster: just above the 'Reports sought for retrieval' row."""
    # The demo's own renderer output, read back to find its row geometry.
    root = ElementTree.parse(svg_path).getroot()  # noqa: S314
    group = next(item for item in root.iter(f"{_SVG}g") if item.get("id") == "prisma-sought")
    rectangle = next(group.iter(f"{_SVG}rect"))
    return (float(rectangle.attrib["y"]) - 18) / float(root.attrib["height"])


def _counter(frame: Image.Image, index: int) -> None:
    draw = ImageDraw.Draw(frame)
    draw.rectangle((1000, 466, 1090, 502), fill=_PANEL)
    _draw_text(draw, (1020, 476), f"{index}/{FRAMES}", ImageFont.load_default(size=16), "#34d399")


def _diagram_frame(picture: Image.Image, title: str, index: int) -> Image.Image:
    small = ImageFont.load_default(size=16)
    frame = Image.new("RGB", SIZE, "#0f172a")
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((24, 24, 1096, 516), radius=18, fill=_PANEL)
    _draw_text(draw, (50, 44), BANNER, small, "#38bdf8")
    _draw_text(draw, (50, 90), title, ImageFont.load_default(size=28), "#e2e8f0")
    fitted = picture.copy()
    fitted.thumbnail((1018, 300), Image.Resampling.LANCZOS)
    frame.paste(fitted, (50 + (1018 - fitted.width) // 2, 142))
    draw.line((50, 456, 1068, 456), fill="#475569", width=1)
    _draw_text(
        draw,
        (50, 476),
        "Browser rendering of the demo's own SVG output; not a screen recording.",
        small,
        "#94a3b8",
    )
    _draw_text(draw, (1020, 476), f"{index}/{FRAMES}", small, "#34d399")
    return frame


def create_preview(
    transcript_path: Path,
    diagram_svg: Path,
    diagram_png: Path,
    output_path: Path,
    still_path: Path,
) -> None:
    for path in (output_path, still_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {path}; choose a new filename.")
    if output_path.resolve() == still_path.resolve():
        raise ValueError("The GIF and static preview need distinct paths.")
    with transcript_path.open(encoding="utf-8") as transcript:
        content = transcript.read(16_385)
    if len(content) > 16_384:
        raise ValueError("The PRISMA flow transcript exceeds its character limit.")
    panels = content.strip().split("\n\n")
    if len(panels) != 4 or any(
        panel.splitlines()[:1] != [title] or len(panel.splitlines()) < 2
        for panel, title in zip(panels, PANEL_TITLES, strict=True)
    ):
        raise ValueError("Expected four executed PRISMA flow transcript panels.")
    with TemporaryDirectory(prefix="prisma-flow-preview-") as temporary:
        rendered = Path(temporary) / "panels.gif"
        render_panels(panels, rendered, banner=BANNER)
        with Image.open(rendered) as animation:
            frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(animation)]
    for index, frame in enumerate(frames, 1):
        _counter(frame, index)
    with Image.open(diagram_png) as image:
        diagram = image.convert("RGB")
    cut = round(_split(diagram_svg) * diagram.height)
    halves = (
        diagram.crop((0, 0, diagram.width, cut)),
        diagram.crop((0, cut, diagram.width, diagram.height)),
    )
    frames += [
        _diagram_frame(half, title, index)
        for index, (half, title) in enumerate(zip(halves, DIAGRAM_TITLES, strict=True), 5)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as output:
        frames[0].save(
            output,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=[3500] * 4 + [5000] * 2,
            loop=0,
            optimize=True,
            disposal=2,
        )
    with still_path.open("xb") as still:
        frames[4].save(still, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--diagram-svg", required=True, type=Path)
    parser.add_argument("--diagram-png", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--still", required=True, type=Path)
    args = parser.parse_args()
    create_preview(args.transcript, args.diagram_svg, args.diagram_png, args.output, args.still)
    print(f"Saved executed-output illustration: {args.output}; still: {args.still}")


if __name__ == "__main__":
    main()
