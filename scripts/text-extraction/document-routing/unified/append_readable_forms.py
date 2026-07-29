"""
Add reconstructed readable forms to combined_result.md.

This runs after finalize_output.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


READABLE_HEADING = "## Reconstructed readable forms"
STRUCTURED_HEADING = "## Structured forms"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-folder",
        type=Path,
        required=True,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    output_folder = (
        args.output_folder.expanduser().resolve()
    )

    combined_path = (
        output_folder / "combined_result.md"
    )
    structured_path = (
        output_folder
        / "forms"
        / "structured_forms.json"
    )
    summary_path = (
        output_folder / "run_summary.json"
    )

    for required_path in (
        combined_path,
        structured_path,
        summary_path,
    ):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Required file not found: "
                f"{required_path}"
            )

    forms_data = json.loads(
        structured_path.read_text(
            encoding="utf-8"
        )
    )
    forms = forms_data.get("forms", [])

    if not forms:
        print(
            "No structured forms found. "
            "Readable-form append skipped."
        )
        return

    section_lines = [
        READABLE_HEADING,
        "",
    ]

    for form in forms:
        readable_text = form.get(
            "readable_text"
        )

        if (
            not readable_text
            and form.get("readable_text_file")
        ):
            readable_path = Path(
                form["readable_text_file"]
            )

            if readable_path.is_file():
                readable_text = (
                    readable_path.read_text(
                        encoding="utf-8"
                    ).strip()
                )

        section_lines.extend(
            [
                (
                    f"### Page "
                    f"{form['page_number']} form"
                ),
                "",
                (
                    f"**Method:** "
                    f"`{form['method']}`"
                ),
                "",
                "```text",
                (
                    readable_text
                    or "[Readable form unavailable]"
                ),
                "```",
                "",
            ]
        )

    readable_section = (
        "\n".join(section_lines).strip()
        + "\n\n"
    )

    combined = combined_path.read_text(
        encoding="utf-8"
    )

    # Remove an older readable-form section when rerunning.
    if READABLE_HEADING in combined:
        before = combined.split(
            READABLE_HEADING,
            1,
        )[0].rstrip()

        if STRUCTURED_HEADING in combined:
            after = (
                STRUCTURED_HEADING
                + combined.split(
                    STRUCTURED_HEADING,
                    1,
                )[1]
            )
        else:
            after = ""

        combined = (
            before
            + "\n\n"
            + readable_section
            + after
        )

    elif STRUCTURED_HEADING in combined:
        combined = combined.replace(
            STRUCTURED_HEADING,
            (
                readable_section
                + STRUCTURED_HEADING
            ),
            1,
        )

    else:
        combined = (
            combined.rstrip()
            + "\n\n"
            + readable_section
        )

    combined_path.write_text(
        combined.rstrip() + "\n",
        encoding="utf-8",
    )

    summary = json.loads(
        summary_path.read_text(
            encoding="utf-8"
        )
    )

    summary["readable_form_pages"] = sum(
        bool(form.get("readable_text"))
        or bool(form.get("readable_text_file"))
        for form in forms
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "Readable forms added to "
        "combined_result.md."
    )
    print(
        "Readable form pages: "
        f"{summary['readable_form_pages']}"
    )


if __name__ == "__main__":
    main()
