from pathlib import Path
import subprocess
import time

import fitz


pdf_path = Path(
    "samples/warc_pdf_samples/scanned_or_image_only/"
    "50d22d70eb9d_cap_2009.pdf"
)

output_folder = Path("outputs/tesseract/first_test")

page_number = 0
dpi = 300
language = "eng"


# Make the output folder if it does not exist
output_folder.mkdir(parents=True, exist_ok=True)


# Check that the PDF exists
if not pdf_path.exists():
    print(f"Could not find PDF: {pdf_path}")
    exit()


# Open the PDF
document = fitz.open(pdf_path)

print(f"PDF: {pdf_path}")
print(f"Number of pages: {document.page_count}")


# Make sure the page exists
if page_number >= document.page_count:
    print("The selected page does not exist.")
    document.close()
    exit()


page = document[page_number]


# First try extracting the existing text with PyMuPDF
pymupdf_text = page.get_text()

pymupdf_output = output_folder / "page_001_pymupdf.txt"
pymupdf_output.write_text(pymupdf_text, encoding="utf-8")

print(f"PyMuPDF extracted {len(pymupdf_text)} characters.")


# Render the PDF page as an image
zoom = dpi / 72
matrix = fitz.Matrix(zoom, zoom)

pixmap = page.get_pixmap(matrix=matrix, alpha=False)

image_path = output_folder / "page_001.png"
pixmap.save(image_path)

document.close()

print(f"Page image saved to: {image_path}")
print(f"Image size: {pixmap.width} x {pixmap.height}")


# Run Tesseract on the image
start_time = time.perf_counter()

tesseract_result = subprocess.run(
    [
        "tesseract",
        str(image_path),
        "stdout",
        "-l",
        language,
    ],
    capture_output=True,
    text=True,
)

end_time = time.perf_counter()


# Check whether Tesseract worked
if tesseract_result.returncode != 0:
    print("Tesseract failed.")
    print(tesseract_result.stderr)
    exit()


ocr_text = tesseract_result.stdout

tesseract_output = output_folder / "page_001_tesseract.txt"
tesseract_output.write_text(ocr_text, encoding="utf-8")


runtime = end_time - start_time

print(f"Tesseract extracted {len(ocr_text)} characters.")
print(f"Tesseract took {runtime:.2f} seconds.")
print(f"OCR text saved to: {tesseract_output}")