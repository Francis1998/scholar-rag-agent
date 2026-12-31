"""Illustrate an executed GRADE demo: its HTML table, then four transcript panels.

The first frame is the top of the demo's own ``table.html``, rasterized by a real browser:

    "Google Chrome" --headless=new --force-device-scale-factor=2 --window-size=1280,900
        --screenshot=table.png file:///<output-dir>/table.html
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont, ImageSequence

from scripts.create_evidence_gif import _draw_text, render_panels
from scripts.demo_grade_summary import PANEL_TITLES

BANNER = "SCHOLAR RAG / GRADE SUMMARY OF FINDINGS"
SIZE = (1120, 540)
CAPTION = "Browser rendering of the demo's own HTML output, cropped below the table."


def create_preview(transcript_path: Path, png: Path, output_path: Path) -> None:
    """Write a new five-frame GIF; an existing file is never replaced."""
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output_path}; choose a new filename.")
    panels = transcript_path.read_text(encoding="utf-8").strip().split("\n\n")
    if [panel.splitlines()[0] for panel in panels] != list(PANEL_TITLES):
        raise ValueError("Expected the four transcript panels of demo_grade_summary.")
    room = (SIZE[0], SIZE[1] - 34)
    with Image.open(png) as image:
        picture = image.convert("RGB")
    picture = picture.crop((0, 0, picture.width, round(picture.width * room[1] / room[0])))
    table = Image.new("RGB", SIZE, "#ffffff")
    table.paste(picture.resize(room, Image.Resampling.LANCZOS), (0, 0))
    draw = ImageDraw.Draw(table)
    draw.rectangle((0, SIZE[1] - 40, *SIZE), fill="#0f172a")
    _draw_text(draw, (20, SIZE[1] - 30), CAPTION, ImageFont.load_default(size=16), "#cbd5e1")
    with TemporaryDirectory(prefix="grade-preview-") as temporary:
        rendered = Path(temporary) / "panels.gif"
        render_panels(panels, rendered, banner=BANNER)
        with Image.open(rendered) as animation:
            frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(animation)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as output:
        table.save(
            output,
            format="GIF",
            save_all=True,
            append_images=frames,
            duration=[7000] + [5000] * 4,
            loop=0,
            optimize=True,
            disposal=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--table-png", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    create_preview(args.transcript, args.table_png, args.output)
    print(f"Saved executed-output illustration: {args.output}")


if __name__ == "__main__":
    main()
