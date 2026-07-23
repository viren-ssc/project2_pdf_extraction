from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import os
import socket
import subprocess
import sys
import tempfile
import time

import fitz


# ---------------------------------------------------------
# Read command-line arguments
# ---------------------------------------------------------

parser = argparse.ArgumentParser(
    description=(
        "Extract text from one PDF using PyMuPDF first "
        "and Tesseract OCR when needed."
    )
)

parser.add_argument(
    "--pdf",
    required=True,
    help="Path to the PDF that should be processed."
)

parser.add_argument(
    "--output-root",
    required=True,
    help="Main folder where the PDF results will be saved."
)

parser.add_argument(
    "--language",
    default="eng",
    help="Tesseract language, such as eng, fra, or eng+fra."
)

parser.add_argument(
    "--dpi",
    type=int,
    default=300,
    help="Resolution used when rendering scanned PDF pages."
)

parser.add_argument(
    "--psm",
    type=int,
    default=3,
    help="Tesseract page segmentation mode."
)

parser.add_argument(
    "--max-pages",
    type=int,
    default=None,
    help="Optional maximum number of pages to process."
)

parser.add_argument(
    "--min-text-characters",
    type=int,
    default=20,
    help=(
        "Minimum number of non-whitespace characters needed "
        "to trust the PyMuPDF text layer."
    )
)

args = parser.parse_args()


# ---------------------------------------------------------
# Set up input and output paths
# ---------------------------------------------------------

pdf_path = Path(args.pdf).resolve()
output_root = Path(args.output_root).resolve()


if not pdf_path.exists():
    print(f"PDF does not exist: {pdf_path}")
    sys.exit(1)


if pdf_path.suffix.lower() != ".pdf":
    print(f"Input file is not a PDF: {pdf_path}")
    sys.exit(1)


output_root.mkdir(parents=True, exist_ok=True)


# When running through a SLURM array, every task receives
# its own array task ID. For a manual run, use "manual".
task_id = os.environ.get(
    "SLURM_ARRAY_TASK_ID",
    "manual"
)

pdf_output_folder = (
    output_root
    / f"task_{task_id}_{pdf_path.stem}"
)

pdf_output_folder.mkdir(
    parents=True,
    exist_ok=True
)


combined_text_path = (
    pdf_output_folder
    / f"{pdf_path.stem}_extracted.txt"
)

page_metrics_path = (
    pdf_output_folder
    / "page_metrics.csv"
)

summary_path = (
    pdf_output_folder
    / "summary.csv"
)


# ---------------------------------------------------------
# Variables used to measure the complete PDF
# ---------------------------------------------------------

job_start_time = time.perf_counter()
start_time_utc = datetime.now(timezone.utc)

total_pages_in_pdf = 0
pages_requested = 0
pages_attempted = 0
pages_successful = 0
pages_failed = 0

pages_using_pymupdf = 0
pages_sent_to_tesseract = 0

characters_extracted = 0

pdf_status = "success"
pdf_error = ""


print("================================================")
print("Starting hybrid PDF extraction")
print("================================================")
print(f"PDF: {pdf_path}")
print(f"Output folder: {pdf_output_folder}")
print(f"Tesseract language: {args.language}")
print(f"Rendering DPI: {args.dpi}")
print(f"Tesseract PSM: {args.psm}")
print(
    f"Minimum PyMuPDF text characters: "
    f"{args.min_text_characters}"
)
print(
    f"SLURM job ID: "
    f"{os.environ.get('SLURM_JOB_ID', 'manual run')}"
)
print(f"SLURM array task: {task_id}")
print(f"Compute node: {socket.gethostname()}")


# ---------------------------------------------------------
# Columns saved for every page
# ---------------------------------------------------------

page_field_names = [
    "page_number",
    "extraction_method",
    "pymupdf_characters",
    "tesseract_characters",
    "output_characters",
    "image_width",
    "image_height",
    "render_seconds",
    "ocr_seconds",
    "total_page_seconds",
    "status",
    "error",
]


# ---------------------------------------------------------
# Open the page metrics CSV and combined text file
# ---------------------------------------------------------

with page_metrics_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as page_metrics_file, combined_text_path.open(
    "w",
    encoding="utf-8"
) as combined_text_file:

    page_writer = csv.DictWriter(
        page_metrics_file,
        fieldnames=page_field_names
    )

    page_writer.writeheader()


    try:
        # PyMuPDF opens the PDF and checks each page for
        # an existing embedded text layer.
        with fitz.open(pdf_path) as document:

            total_pages_in_pdf = document.page_count


            if args.max_pages is None:
                pages_requested = total_pages_in_pdf
            else:
                pages_requested = min(
                    total_pages_in_pdf,
                    args.max_pages
                )


            print(f"Total pages in PDF: {total_pages_in_pdf}")
            print(f"Pages being processed: {pages_requested}")


            # Tesseract needs an image as input.
            # Temporary PNG files are stored in this folder.
            # The folder is deleted automatically after the PDF
            # has finished processing.
            with tempfile.TemporaryDirectory(
                dir=pdf_output_folder
            ) as temporary_folder_name:

                temporary_folder = Path(
                    temporary_folder_name
                )


                for page_index in range(pages_requested):

                    page_number = page_index + 1
                    pages_attempted += 1

                    print()
                    print(
                        f"Processing page "
                        f"{page_number} of {pages_requested}"
                    )

                    page_start_time = time.perf_counter()


                    # Reset page variables so values from the
                    # previous page are not reused.
                    extraction_method = ""

                    pymupdf_characters = 0
                    tesseract_characters = 0
                    output_characters = 0

                    image_width = 0
                    image_height = 0

                    render_seconds = 0
                    ocr_seconds = 0

                    page_status = "success"
                    page_error = ""


                    try:
                        page = document[page_index]


                        # -------------------------------------
                        # First try PyMuPDF
                        # -------------------------------------

                        pymupdf_text = page.get_text("text")

                        # Remove surrounding whitespace only when
                        # counting characters. The original text is
                        # still saved so its line breaks are preserved.
                        pymupdf_characters = len(
                            pymupdf_text.strip()
                        )


                        if (
                            pymupdf_characters
                            >= args.min_text_characters
                        ):
                            # There is enough embedded text, so OCR
                            # is not required for this page.
                            extraction_method = "pymupdf"
                            output_text = pymupdf_text

                            pages_using_pymupdf += 1

                            print(
                                "Extraction method: PyMuPDF"
                            )

                            print(
                                f"PyMuPDF characters: "
                                f"{pymupdf_characters}"
                            )


                        else:
                            # PyMuPDF found little or no useful text.
                            # The page is treated as scanned and sent
                            # to Tesseract.
                            extraction_method = "tesseract"
                            pages_sent_to_tesseract += 1

                            print(
                                "Extraction method: Tesseract"
                            )

                            print(
                                f"PyMuPDF found only "
                                f"{pymupdf_characters} characters."
                            )


                            # ---------------------------------
                            # Render the page as a PNG
                            # ---------------------------------

                            render_start_time = (
                                time.perf_counter()
                            )

                            pixmap = page.get_pixmap(
                                dpi=args.dpi,
                                alpha=False
                            )

                            image_width = pixmap.width
                            image_height = pixmap.height

                            image_path = (
                                temporary_folder
                                / f"page_{page_number:05d}.png"
                            )

                            pixmap.save(image_path)

                            render_seconds = (
                                time.perf_counter()
                                - render_start_time
                            )


                            # ---------------------------------
                            # Run Tesseract OCR
                            # ---------------------------------

                            ocr_start_time = (
                                time.perf_counter()
                            )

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

                            ocr_seconds = (
                                time.perf_counter()
                                - ocr_start_time
                            )


                            if (
                                tesseract_result.returncode
                                != 0
                            ):
                                raise RuntimeError(
                                    tesseract_result.stderr.strip()
                                )


                            output_text = (
                                tesseract_result.stdout
                            )

                            tesseract_characters = len(
                                output_text.strip()
                            )

                            print(
                                f"Tesseract characters: "
                                f"{tesseract_characters}"
                            )


                        # -------------------------------------
                        # Save the successful page output
                        # -------------------------------------

                        output_characters = len(
                            output_text.strip()
                        )

                        characters_extracted += (
                            output_characters
                        )

                        pages_successful += 1


                        # Include the selected extraction method in
                        # the page heading.
                        combined_text_file.write(
                            f"\n\n--- Page {page_number} "
                            f"[{extraction_method}] ---\n\n"
                        )

                        combined_text_file.write(
                            output_text
                        )

                        combined_text_file.flush()


                    except Exception as error:

                        pages_failed += 1
                        page_status = "failed"
                        page_error = str(error)

                        print(
                            f"Page {page_number} failed: "
                            f"{page_error}"
                        )


                    total_page_seconds = (
                        time.perf_counter()
                        - page_start_time
                    )


                    # Save the page measurements immediately.
                    # This helps preserve earlier results if a later
                    # page or job fails.
                    page_writer.writerow(
                        {
                            "page_number":
                                page_number,

                            "extraction_method":
                                extraction_method,

                            "pymupdf_characters":
                                pymupdf_characters,

                            "tesseract_characters":
                                tesseract_characters,

                            "output_characters":
                                output_characters,

                            "image_width":
                                image_width,

                            "image_height":
                                image_height,

                            "render_seconds":
                                round(
                                    render_seconds,
                                    4
                                ),

                            "ocr_seconds":
                                round(
                                    ocr_seconds,
                                    4
                                ),

                            "total_page_seconds":
                                round(
                                    total_page_seconds,
                                    4
                                ),

                            "status":
                                page_status,

                            "error":
                                page_error,
                        }
                    )

                    page_metrics_file.flush()

                    print(
                        f"Page runtime: "
                        f"{total_page_seconds:.2f} seconds"
                    )


    except Exception as error:

        pdf_status = "failed"
        pdf_error = str(error)

        print(f"Could not process PDF: {pdf_error}")


# If the PDF opened but one or more pages failed,
# mark the PDF as a partial failure.
if pdf_status != "failed" and pages_failed > 0:
    pdf_status = "partial_failure"


# ---------------------------------------------------------
# Calculate final PDF-level measurements
# ---------------------------------------------------------

end_time_utc = datetime.now(timezone.utc)

total_runtime_seconds = (
    time.perf_counter()
    - job_start_time
)


if pages_attempted > 0:
    seconds_per_attempted_page = (
        total_runtime_seconds
        / pages_attempted
    )

    attempted_pages_per_minute = (
        pages_attempted
        / total_runtime_seconds
        * 60
    )

    page_success_rate = (
        pages_successful
        / pages_attempted
    )

    ocr_avoidance_rate = (
        pages_using_pymupdf
        / pages_attempted
    )

else:
    seconds_per_attempted_page = 0
    attempted_pages_per_minute = 0
    page_success_rate = 0
    ocr_avoidance_rate = 0


if pages_successful > 0:
    seconds_per_successful_page = (
        total_runtime_seconds
        / pages_successful
    )

    successful_pages_per_minute = (
        pages_successful
        / total_runtime_seconds
        * 60
    )

else:
    seconds_per_successful_page = 0
    successful_pages_per_minute = 0


# ---------------------------------------------------------
# Save the complete PDF summary
# ---------------------------------------------------------

summary_row = {
    "pdf_name":
        pdf_path.name,

    "pdf_path":
        str(pdf_path),

    "pdf_size_mb":
        round(
            pdf_path.stat().st_size
            / (1024 * 1024),
            2
        ),

    "total_pages_in_pdf":
        total_pages_in_pdf,

    "pages_requested":
        pages_requested,

    "pages_attempted":
        pages_attempted,

    "pages_successful":
        pages_successful,

    "pages_failed":
        pages_failed,

    "pages_using_pymupdf":
        pages_using_pymupdf,

    "pages_sent_to_tesseract":
        pages_sent_to_tesseract,

    "ocr_avoidance_rate":
        round(
            ocr_avoidance_rate,
            4
        ),

    "page_success_rate":
        round(
            page_success_rate,
            4
        ),

    "characters_extracted":
        characters_extracted,

    "total_runtime_seconds":
        round(
            total_runtime_seconds,
            4
        ),

    "seconds_per_attempted_page":
        round(
            seconds_per_attempted_page,
            4
        ),

    "seconds_per_successful_page":
        round(
            seconds_per_successful_page,
            4
        ),

    "attempted_pages_per_minute":
        round(
            attempted_pages_per_minute,
            4
        ),

    "successful_pages_per_minute":
        round(
            successful_pages_per_minute,
            4
        ),

    "language":
        args.language,

    "dpi":
        args.dpi,

    "psm":
        args.psm,

    "min_text_characters":
        args.min_text_characters,

    "pdf_status":
        pdf_status,

    "pdf_error":
        pdf_error,

    "start_time_utc":
        start_time_utc.isoformat(),

    "end_time_utc":
        end_time_utc.isoformat(),

    "compute_node":
        socket.gethostname(),

    "slurm_job_id":
        os.environ.get(
            "SLURM_JOB_ID",
            ""
        ),

    "slurm_array_job_id":
        os.environ.get(
            "SLURM_ARRAY_JOB_ID",
            ""
        ),

    "slurm_array_task_id":
        os.environ.get(
            "SLURM_ARRAY_TASK_ID",
            ""
        ),
}


with summary_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as summary_file:

    writer = csv.DictWriter(
        summary_file,
        fieldnames=summary_row.keys()
    )

    writer.writeheader()
    writer.writerow(summary_row)


# ---------------------------------------------------------
# Print the final result
# ---------------------------------------------------------

print()
print("================================================")
print("PDF processing finished")
print("================================================")
print(f"PDF status: {pdf_status}")
print(f"Pages attempted: {pages_attempted}")
print(f"Pages successful: {pages_successful}")
print(f"Pages failed: {pages_failed}")
print(f"Pages using PyMuPDF: {pages_using_pymupdf}")
print(
    f"Pages sent to Tesseract: "
    f"{pages_sent_to_tesseract}"
)
print(
    f"OCR avoidance rate: "
    f"{ocr_avoidance_rate * 100:.1f}%"
)
print(f"Characters extracted: {characters_extracted}")
print(
    f"Total runtime: "
    f"{total_runtime_seconds:.2f} seconds"
)
print(
    f"Successful pages per minute: "
    f"{successful_pages_per_minute:.2f}"
)
print(f"Text output: {combined_text_path}")
print(f"Page metrics: {page_metrics_path}")
print(f"PDF summary: {summary_path}")


if pdf_status == "failed":
    sys.exit(1)