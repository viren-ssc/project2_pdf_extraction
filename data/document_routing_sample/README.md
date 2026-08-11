# Document Routing Evaluation Sample

This sample pack contains five matched digital/scanned PDF pairs. Each pair has the same visible information so extraction and routing methods can be compared fairly.

## PDFs

- `01_digital_text.pdf` and `01_scanned_text.pdf`
- `02_digital_table.pdf` and `02_scanned_table.pdf`
- `03_digital_form.pdf` and `03_scanned_form.pdf`
- `04_digital_chart.pdf` and `04_scanned_chart.pdf`
- `05_digital_mixed.pdf` and `05_scanned_mixed.pdf`

The digital PDFs contain native PDF text and vector elements. The digital form also contains interactive AcroForm fields.

The scanned PDFs are image-only PDFs created by rasterizing the matching digital page and applying mild scan-like degradation. They intentionally contain no embedded text layer or interactive fields.

## Ground truth

- `ground_truth/page_labels.csv` contains page-level routing labels.
- `ground_truth/expected_content.json` contains the expected table data, chart values, form fields, and semantic summaries.
- `ground_truth/verification_report.json` records basic PyMuPDF checks for embedded text, widgets, and detected tables.

## Suggested routes

- Normal digital text: PyMuPDF or another native PDF parser
- Normal scanned text: OCR
- Table, chart, form, or mixed page: layout detector followed by a specialized extractor or multimodal model

The active `final-1.5` pipeline records scan candidacy per page, but forced
full-page OCR is currently enabled only when every page in the document falls
below the native-text threshold. These fixtures can expose mixed-page routing
behavior, but the pipeline must not yet be described as fully page-selective.

## Evaluation ideas

The checked-in evaluator currently targets the legacy
`outputs/unified/eval_*` runs. It does not yet provide a regression suite for
`outputs/final/` without corresponding path and manifest changes.

Compare digital and scanned versions using:

- Correct page classification
- Table row and column accuracy
- Chart value accuracy
- Form field exact match
- Semantic-summary correctness
- Hallucinated or missing values
- Runtime per page
- Peak CPU/GPU memory
