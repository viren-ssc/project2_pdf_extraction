# CanAI Project 2 Synthetic PDF Benchmark

This folder contains synthetic PDFs designed for early OCR and PDF text-extraction experiments. Every document has a matching UTF-8 ground-truth text file.

## Important scope

Use this folder to develop code, compare extraction libraries, and learn evaluation metrics. It is controlled synthetic data, not a substitute for the final evaluation on real Government of Canada archive PDFs. A strong final Project 2 report will be added a subset of real-GC sample supplied after curation by a teammate or supervisor.

## Contents

- `pdfs/`: the test PDFs.
- `ground_truth/`: expected human-readable text, separated by page markers.

## Suggested first experiment

1. Run PyMuPDF, pypdf, and pdfplumber on every PDF.
2. Run Tesseract or another OCR method on image-only and hybrid PDFs.
3. Preserve raw outputs separately by method.
4. Record runtime, failures, page count, and whether the method chose digital extraction or OCR.

## Expected behavior by document group

- Files 01-08 and 12 are born-digital and normally have usable text layers.
- Files 09-11 are image-only scans and require OCR for meaningful text.
- File 13 contains a deliberately incorrect invisible text layer; naive digital extraction returns unrelated text even though the visible page is a bridge notice.

## Fair evaluation notes

- Reading order can differ even when all words are present. Score text accuracy and layout quality separately.
- Do not use the ground-truth files as input to the extraction systems.
- Keep the raw extracted text before applying cleanup rules.
