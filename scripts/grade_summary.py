"""Build a GRADE Summary of Findings table from a JSON request file, offline."""

import argparse
import json
import sys
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from storage.grade_render import SummaryFormat, export_summary
from storage.grade_summary import (
    MAX_REQUEST_BYTES,
    SummaryOfFindingsRequest,
    summarize_findings,
    unique_keys,
)
from storage.paper_collections import CollectionError


def main(argv: list[str] | None = None) -> None:
    """Write the table to standard output; exit 2 when the request cannot be used."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="JSON request, as for the HTTP endpoint")
    parser.add_argument(
        "--format", choices=get_args(SummaryFormat), default="markdown", help="Default: markdown"
    )
    arguments = parser.parse_args(argv)
    try:
        with arguments.request.open("rb") as source:
            raw = source.read(MAX_REQUEST_BYTES + 1)
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("the request is larger than 20 MB")
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_keys)
        result = summarize_findings(SummaryOfFindingsRequest.model_validate(data))
    except ValidationError as exc:
        problems = "\n".join(
            f"  {'.'.join(str(part) for part in error['loc']) or 'request'}: {error['msg']}"
            for error in exc.errors()[:20]
        )
        parser.error(f"the request is invalid; nothing was calculated\n{problems}")
    except (OSError, ValueError, RecursionError, CollectionError) as exc:
        parser.error(str(exc))
    # Bytes keep the CSV line ends and the circles intact on every platform.
    sys.stdout.buffer.write(export_summary(result, arguments.format).content.encode("utf-8"))


if __name__ == "__main__":
    main()
