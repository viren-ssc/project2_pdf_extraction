# Run this script from the root directory of the project to extract text from all PDF files in the "data/pdfs" folder and save the extracted text to the "outputs/PyMuPDF_outputs" folder.
# The path should be: ~/canai_projects/project2_pdf_extraction -> Run from this path
# Run using the command: python scripts/text-extraction/PyMuPDF_script.py

from pathlib import Path

import fitz


pdf_path = Path("data/synthetic_pdf").glob("*.pdf")
output_path = Path("outputs/PyMuPDF_outputs/")

for pdf in pdf_path:
    document = fitz.open(pdf)
    
    extracted_text = ""

    for page in document:
        extracted_text += page.get_text()

    document.close()
    pdf_name = pdf.stem
    output_file = output_path / f"{pdf_name}_extracted.txt"
    output_file.write_text(extracted_text, encoding="utf-8")

    print(f"Text extracted from: {pdf}")
    print(f"Output saved to: {output_file}")