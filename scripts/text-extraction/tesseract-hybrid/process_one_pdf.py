"""
Hybrid PDF text extraction.

This script processes one PDF at a time.

For each page:
1. Try to extract the existing text with PyMuPDF.
2. Keep the PyMuPDF text when enough characters are found.
3. Render the page as an image when little or no text is found.
4. Send the image to Tesseract OCR.
5. Save the text from every page in one text file.
6. Save a compact JSON summary for later analysis.

The script can be run manually or through a SLURM job array.
"""

from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import fitz


# =========================================================
# Read the command-line arguments
# =========================================================

parser = argparse.ArgumentParser(
    description=(
        "Extract text with PyMuPDF first and use Tesseract OCR "
        "when a page has little or no embedded text."
    )
)

parser.add_argument(
    "--pdf",
    required=True,
    help="Path to the PDF that should be processed.",
)

parser.add_argument(
    "--output-root",
    required=True,
    help="Main folder where the output files will be saved.",
)

parser.add_argument(
    "--language",
    default="eng+fra",
    help="Tesseract language setting, such as eng, fra, or eng+fra.",
)

parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="Resolution used when rendering a page for OCR.",
)

parser.add_argument(
    "--psm",
    type=int,
    default=3,
    help="Tesseract page segmentation mode.",
)

parser.add_argument(
    "--max-pages",
    type=int,
    default=None,
    help="Optional page limit for smaller tests.",
)

parser.add_argument(
    "--min-text-characters",
    type=int,
    default=20,
    help=(
        "Minimum number of non-whitespace characters required "
        "before the PyMuPDF text layer is used."
    ),
)

args = parser.parse_args()


# Stop early when an invalid numeric setting is provided.
if args.dpi <= 0:
    parser.error("--dpi must be greater than 0.")

if args.max_pages is not None and args.max_pages <= 0:
    parser.error("--max-pages must be greater than 0.")

if args.min_text_characters < 0:
    parser.error("--min-text-characters cannot be negative.")


# =========================================================
# Prepare the input and output paths
# =========================================================

pdf_path = Path(args.pdf).resolve()
output_root = Path(args.output_root).resolve()


# Make sure the input exists before starting the extraction.
if not pdf_path.is_file():
    print(
        f"Error: PDF could not be found: {pdf_path}",
        file=sys.stderr,
    )
    sys.exit(1)


# This worker is only meant to process PDF files.
if pdf_path.suffix.lower() != ".pdf":
    print(
        f"Error: Input file is not a PDF: {pdf_path}",
        file=sys.stderr,
    )
    sys.exit(1)


output_root.mkdir(
    parents=True,
    exist_ok=True,
)


# Every SLURM array task gets a different task ID.
# "manual" is used when the script is run outside SLURM.
task_id = os.environ.get(
    "SLURM_ARRAY_TASK_ID",
    "manual",
)


# Give each PDF its own folder so parallel tasks do not write
# to the same output files.
pdf_output_folder = (
    output_root
    / f"task_{task_id}_{pdf_path.stem}"
)

pdf_output_folder.mkdir(
    parents=True,
    exist_ok=True,
)


# All extracted page text is saved in one text file.
text_output_path = (
    pdf_output_folder
    / f"{pdf_path.stem}_extracted.txt"
)


# A small JSON file stores the main experiment measurements.
summary_output_path = (
    pdf_output_folder
    / "summary.json"
)


# =========================================================
# Set up the measurements used for analysis
# =========================================================

start_time = time.perf_counter()

total_pages_in_pdf = 0
pages_to_process = 0
pages_attempted = 0
pages_successful = 0
pages_failed = 0
pages_with_empty_output = 0

pages_using_pymupdf = 0
pages_sent_to_tesseract = 0

characters_extracted = 0

failed_page_details = []

pdf_status = "success"
pdf_error = ""


# Keep the SLURM log short, but show which PDF started.
print(
    f"Processing {pdf_path.name} "
    f"| task={task_id}"
)


# =========================================================
# Process the PDF
# =========================================================

try:
    with fitz.open(pdf_path) as document:

        total_pages_in_pdf = document.page_count


        # Process the whole PDF unless a smaller test limit was given.
        if args.max_pages is None:
            pages_to_process = total_pages_in_pdf
        else:
            pages_to_process = min(
                total_pages_in_pdf,
                args.max_pages,
            )


        # Tesseract needs an image file. The TemporaryDirectory
        # is removed automatically when this PDF is finished.
        with tempfile.TemporaryDirectory(
            dir=pdf_output_folder,
        ) as temporary_folder_name:

            temporary_folder = Path(
                temporary_folder_name
            )


            # Save the extracted text from every page in one file.
            with text_output_path.open(
                "w",
                encoding="utf-8",
            ) as output_file:

                for page_index in range(pages_to_process):

                    page_number = page_index + 1
                    pages_attempted += 1

                    extraction_method = ""
                    output_text = ""
                    image_path = None


                    try:
                        page = document[page_index]


                        # -------------------------------------
                        # First try the existing PDF text layer
                        # -------------------------------------

                        # PyMuPDF reads text already stored in the PDF.
                        # It is fast, but it does not perform OCR here.
                        pymupdf_text = page.get_text("text")

                        pymupdf_character_count = len(
                            pymupdf_text.strip()
                        )


                        if (
                            pymupdf_character_count
                            >= args.min_text_characters
                        ):
                            # Enough embedded text was found, so use it
                            # without running the slower OCR step.
                            extraction_method = "pymupdf"
                            output_text = pymupdf_text
                            pages_using_pymupdf += 1


                        else:
                            # ---------------------------------
                            # Use Tesseract for this page
                            # ---------------------------------

                            # Little or no embedded text was found.
                            # Render the visible page and send it to OCR.
                            extraction_method = "tesseract"
                            pages_sent_to_tesseract += 1


                            pixmap = page.get_pixmap(
                                dpi=args.dpi,
                                alpha=False,
                            )

                            image_path = (
                                temporary_folder
                                / f"page_{page_number:05d}.png"
                            )

                            pixmap.save(image_path)


                            # "stdout" tells Tesseract to return the
                            # recognized text directly to Python.
                            tesseract_result = subprocess.run(
                                [
                                    "tesseract",
                                    str(image_path),
                                    "stdout",
                                    "-l",
                                    args.language,
                                    "--psm",
                                    str(args.psm),
                                ],
                                capture_output=True,
                                text=True,
                                encoding="utf-8",
                                errors="replace",
                            )


                            if tesseract_result.returncode != 0:
                                error_message = (
                                    tesseract_result.stderr.strip()
                                )

                                if not error_message:
                                    error_message = (
                                        "Tesseract returned an error."
                                    )

                                raise RuntimeError(
                                    error_message
                                )


                            output_text = (
                                tesseract_result.stdout
                            )


                        # -------------------------------------
                        # Save the result for this page
                        # -------------------------------------

                        output_character_count = len(
                            output_text.strip()
                        )


                        # A page can run successfully and still return
                        # no recognized text.
                        if output_character_count == 0:
                            pages_with_empty_output += 1


                        characters_extracted += (
                            output_character_count
                        )

                        pages_successful += 1


                        # The page heading records which extraction
                        # method was selected for that page.
                        output_file.write(
                            f"\n\n--- Page {page_number} "
                            f"[{extraction_method}] ---\n\n"
                        )

                        output_file.write(output_text)


                    except Exception as error:

                        pages_failed += 1

                        failed_page_details.append(
                            {
                                "page_number": page_number,
                                "error": str(error),
                            }
                        )


                        # Add a marker so the missing page is visible
                        # when the extracted text file is inspected.
                        output_file.write(
                            f"\n\n--- Page {page_number} "
                            f"[failed] ---\n\n"
                        )


                        # Only failures are printed while pages run.
                        print(
                            f"Warning: page {page_number} failed: "
                            f"{error}",
                            file=sys.stderr,
                        )


                    finally:
                        # Remove the rendered PNG after Tesseract is done.
                        # This prevents temporary images from using space.
                        if (
                            image_path is not None
                            and image_path.exists()
                        ):
                            image_path.unlink()


except Exception as error:

    # This normally means the PDF could not be opened or an
    # error happened outside the individual page loop.
    pdf_status = "failed"
    pdf_error = str(error)

    print(
        f"Error: could not process {pdf_path.name}: {error}",
        file=sys.stderr,
    )


# The PDF is a partial failure when it opened, but one or more
# pages could not be processed.
if pdf_status != "failed" and pages_failed > 0:
    pdf_status = "partial_failure"


# =========================================================
# Calculate the final measurements
# =========================================================

total_runtime_seconds = (
    time.perf_counter()
    - start_time
)


if pages_attempted > 0:
    seconds_per_page = (
        total_runtime_seconds
        / pages_attempted
    )

    pages_per_minute = (
        pages_attempted
        / total_runtime_seconds
        * 60
    )

else:
    seconds_per_page = 0
    pages_per_minute = 0


# Use only pages that reached one of the extraction methods.
# This prevents a page-loading failure from changing the rate.
routed_pages = (
    pages_using_pymupdf
    + pages_sent_to_tesseract
)


if routed_pages > 0:
    ocr_avoidance_rate = (
        pages_using_pymupdf
        / routed_pages
    )
else:
    ocr_avoidance_rate = 0


# =========================================================
# Save a compact JSON summary
# =========================================================

# These fields are focused on the information needed to
# analyze the hybrid technique:
# - reliability,
# - routing between PyMuPDF and Tesseract,
# - amount of text extracted,
# - and processing speed.
summary = {
    "pdf_name": pdf_path.name,
    "status": pdf_status,

    "total_pages": total_pages_in_pdf,
    "pages_processed": pages_attempted,
    "pages_successful": pages_successful,
    "pages_failed": pages_failed,
    "empty_pages": pages_with_empty_output,

    "pymupdf_pages": pages_using_pymupdf,
    "tesseract_pages": pages_sent_to_tesseract,
    "ocr_avoidance_rate": round(
        ocr_avoidance_rate,
        4,
    ),

    "characters_extracted": characters_extracted,
    "runtime_seconds": round(
        total_runtime_seconds,
        4,
    ),
    "seconds_per_page": round(
        seconds_per_page,
        4,
    ),
    "pages_per_minute": round(
        pages_per_minute,
        4,
    ),

    # Keep the main settings so results from different runs
    # can still be compared fairly.
    "language": args.language,
    "dpi": args.dpi,
    "psm": args.psm,
    "min_text_characters": args.min_text_characters,
}


# Error details are only added when something actually failed.
# Successful summaries therefore stay small and easy to read.
if pdf_error:
    summary["error"] = pdf_error

if failed_page_details:
    summary["failed_page_details"] = (
        failed_page_details
    )


summary_output_path.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    ),
    encoding="utf-8",
)


# =========================================================
# Print one short final result
# =========================================================

print(
    f"Finished {pdf_path.name} "
    f"| status={pdf_status} "
    f"| pages={pages_successful}/{pages_attempted} "
    f"| PyMuPDF={pages_using_pymupdf} "
    f"| Tesseract={pages_sent_to_tesseract} "
    f"| empty={pages_with_empty_output} "
    f"| runtime={total_runtime_seconds:.2f}s"
)

print(f"Saved to: {pdf_output_folder}")


# Return an error code only when the entire PDF failed.
# Partial results are kept when only individual pages fail.
if pdf_status == "failed":
    sys.exit(1)