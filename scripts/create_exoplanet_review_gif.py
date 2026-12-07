"""Render the homepage animation from a fresh offline CLI run, not canned answers."""

import argparse
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont


def _frame(number: int, heading: str, paragraphs: list[str]) -> Image.Image:
    frame = Image.new("RGB", (760, 360), "#142433")
    draw = ImageDraw.Draw(frame)
    draw.text((28, 22), heading, font=ImageFont.load_default(size=38), fill="#f1f8fb")
    body = ImageFont.load_default(size=27)
    y: float = 92
    for paragraph in paragraphs:
        text = textwrap.fill(paragraph, width=49, break_long_words=False, break_on_hyphens=False)
        _, _, right, bottom = draw.multiline_textbbox((28, y), text, font=body, spacing=5)
        if right > 732 or bottom > 296:
            raise ValueError("The measured text no longer fits the homepage frame.")
        draw.multiline_text((28, y), text, font=body, fill="#e1eef4", spacing=5)
        y = bottom + 16
    draw.line((28, 312, 732, 312), fill="#496474")
    footer = ImageFont.load_default(size=19)
    draw.text((28, 324), "Offline CLI run  /  original teaching notes", font=footer, fill="#9edbd1")
    draw.text((690, 324), f"{number}/4", font=footer, fill="#9edbd1")
    return frame


def create_gif(output: Path) -> None:
    """Run the documented CLI; use its actual passages, refusal, trace and digest."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        directory = Path(scratch) / "run"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.demo_exoplanet_review",
                "--output-dir",
                str(directory),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        preview = json.loads((directory / "preview.json").read_bytes())
        failed = json.loads((directory / "one-note-events.json").read_bytes())
        bundle = json.loads((directory / "evidence.json").read_bytes())
    plan = preview["plan"]
    error = failed[-1]["payload"]
    diagnostic = error["payload"]
    gate = diagnostic["evidence_assessment"]
    generations = sum(e["event_type"] == "generation_record" for e in failed)
    transitions = [e["payload"] for e in bundle["events"] if e["event_type"] == "state_transition"]
    states = [transitions[0]["from_state"], *(step["to_state"] for step in transitions)]
    digest = preview["context_sha256"]
    if digest != bundle["snapshot"]["context_sha256"]:
        raise ValueError("Preview and frozen evidence differ.")
    frames = (
        _frame(
            1,
            "Ask a comparison question",
            [
                bundle["query"],
                f"Plan: {plan['observation']['intent']}",
                " / ".join(task["task_id"] for task in plan["tasks"]),
            ],
        ),
        _frame(
            2,
            "Read the two source passages",
            [
                f"{source['rank']}. {source['chunk']['text'].split('. ', 1)[0]}."
                for source in preview["sources"]
            ],
        ),
        _frame(
            3,
            "Withhold one note",
            [
                f"{error['to_state']}: {gate['observed_documents']} of "
                f"{gate['required_documents']} documents",
                diagnostic["code"],
                f"Generation records: {generations}",
            ],
        ),
        _frame(
            4,
            "Restore both notes",
            [
                f"{bundle['status']}: {len(bundle['answer']['citations'])} citations, "
                f"provider: {bundle['generation']['provider']}",
                " -> ".join(states),
                f"Matching context SHA-256 (prefix): {digest[:16]}",
            ],
        ),
    )
    frames[0].save(
        output,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=[4500, 5500, 4500, 5500],
        loop=0,
        optimize=True,
        disposal=2,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/assets/exoplanet-review.gif"))
    args = parser.parse_args()
    create_gif(args.output)
    print(f"Rendered {args.output} from a fresh offline CLI run.")


if __name__ == "__main__":
    main()
