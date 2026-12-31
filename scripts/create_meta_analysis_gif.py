"""Illustrate an executed meta-analysis demo: its plot, then four transcript panels.

The first frame is the demo's own SVG, rasterized by a real browser and cropped below the
axis; the notes under the plot are left to the SVG itself. For example:

    "Google Chrome" --headless=new --force-device-scale-factor=2 --window-size=1120,<height>
        --screenshot=forest-plot.png file:///<output-dir>/forest-plot.svg

The transcript decides which demo it is: ``demo_meta_analysis`` with its forest plot or
``demo_meta_sensitivity`` with its funnel plot.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from PIL import Image, ImageDraw, ImageFont, ImageSequence

from scripts.create_evidence_gif import _draw_text, render_panels
from scripts.demo_meta_analysis import PANEL_TITLES
from scripts.demo_meta_sensitivity import PANEL_TITLES as SENSITIVITY_TITLES

# The panel titles of each demo, with its banner and the start of the first note under its plot.
DEMOS = {
    PANEL_TITLES: ("SCHOLAR RAG / META-ANALYSIS", "Heterogeneity"),
    SENSITIVITY_TITLES: ("SCHOLAR RAG / META-ANALYSIS SENSITIVITY", "Centre line"),
}
SIZE = (1120, 540)
CAPTION = "Browser rendering of the demo's own SVG output, cropped above its notes."
_SVG = "{http://www.w3.org/2000/svg}"


def _plot_share(svg_path: Path, first_note: str) -> float:
    """The part of the picture above its first note, as a share of the full height."""
    # The demo's own renderer output, read back to find where the notes start.
    root = ElementTree.parse(svg_path).getroot()  # noqa: S314
    note = next(
        item for item in root.iter(f"{_SVG}text") if (item.text or "").startswith(first_note)
    )
    return (float(note.attrib["y"]) - 13) / float(root.attrib["height"])


def create_preview(transcript_path: Path, svg: Path, png: Path, output_path: Path) -> None:
    """Write a new five-frame GIF; an existing file is never replaced."""
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output_path}; choose a new filename.")
    panels = transcript_path.read_text(encoding="utf-8").strip().split("\n\n")
    demo = DEMOS.get(tuple(panel.splitlines()[0] for panel in panels))
    if demo is None:
        raise ValueError("Expected the four transcript panels of a meta-analysis demo.")
    banner, first_note = demo
    with Image.open(png) as image:
        picture = image.convert("RGB")
    picture = picture.crop(
        (0, 0, picture.width, round(_plot_share(svg, first_note) * picture.height))
    )
    picture.thumbnail((SIZE[0], SIZE[1] - 34), Image.Resampling.LANCZOS)
    plot = Image.new("RGB", SIZE, "#ffffff")
    plot.paste(picture, ((SIZE[0] - picture.width) // 2, 0))
    draw = ImageDraw.Draw(plot)
    draw.rectangle((0, SIZE[1] - 32, *SIZE), fill="#0f172a")
    _draw_text(draw, (20, SIZE[1] - 26), CAPTION, ImageFont.load_default(size=16), "#cbd5e1")
    with TemporaryDirectory(prefix="meta-analysis-preview-") as temporary:
        rendered = Path(temporary) / "panels.gif"
        render_panels(panels, rendered, banner=banner)
        with Image.open(rendered) as animation:
            frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(animation)]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as output:
        plot.save(
            output,
            format="GIF",
            save_all=True,
            append_images=frames,
            duration=[6000] + [4500] * 4,
            loop=0,
            optimize=True,
            disposal=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--diagram-svg", required=True, type=Path)
    parser.add_argument("--diagram-png", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    create_preview(args.transcript, args.diagram_svg, args.diagram_png, args.output)
    print(f"Saved executed-output illustration: {args.output}")


if __name__ == "__main__":
    main()
