# Final PDF Extraction Pipeline

This folder contains the cleaned final version of the Project 2 extraction
pipeline. The complete Python logic is in one file:

```text
pipeline.py
```

The script is divided into four clearly marked stages because the project uses
three different Conda environments.

```text
PDF
 ↓
1. PyMuPDF inspection
   - Reads native text
   - Detects scan candidates
   - Extracts interactive form widgets
 ↓
2. Docling extraction
   - Extracts normal text and OCR text
   - Extracts tables to CSV
   - Detects and crops pictures
   - Classifies chart candidates
   - Structures form content
 ↓
3. Granite chart extraction
   - Runs only on chart crops queued by Docling
   - Produces chart CSV and a chart summary
 ↓
4. Finalization
   - Merges text, tables, forms, and charts
   - Creates the final Markdown and JSON files
   - Creates a compact runtime and completion summary
```

## Why one Python file still has several jobs

The stages cannot all run in one Python process because their packages are in
separate environments:

| Stage | Environment |
|---|---|
| `inspect` | `canai-rag` |
| `extract` | `canai-docling` |
| `charts` | `canai-granite-v100` |
| `finalize` | `canai-docling` |

The imports for PyMuPDF, Docling, and Granite are placed inside their stage
functions. This lets every environment use the same script without requiring
all libraries to be installed together.

## Main commands

The SLURM scripts call these commands automatically:

```bash
python pipeline.py inspect \
  --pdf input.pdf \
  --output-folder outputs/final/example
```

```bash
python pipeline.py extract \
  --pdf input.pdf \
  --output-folder outputs/final/example \
  --inspection-json outputs/final/example/pymupdf_inspection.json \
  --form-schema form_schema.json \
  --languages eng fra
```

```bash
python pipeline.py charts \
  --tasks-jsonl outputs/final/example/chart_tasks.jsonl
```

```bash
python pipeline.py finalize \
  --output-folder outputs/final/example
```

## Normal submission

From the project root:

```bash
bash slurm/final/submit_final_pipeline.sh \
  data/document_routing_sample/pdfs/05_digital_mixed.pdf \
  final_digital_mixed
```

An optional third argument supplies a schema for a known flattened form:

```bash
bash slurm/final/submit_final_pipeline.sh \
  data/document_routing_sample/pdfs/03_scanned_form.pdf \
  final_scanned_form \
  scripts/text-extraction/document-routing/final/form_schema.json
```

Do not supply the synthetic schema for an unrelated real form. Without a
schema, interactive forms are still extracted from widgets and flattened forms
are preserved as generic partial candidates.

The submission script creates three dependent jobs:

```text
CPU extraction → GPU chart stage → finalization
```

The GPU stage exits immediately when no chart tasks were detected.

## Important output files

```text
outputs/final/<run-name>/
├── pymupdf_inspection.json
├── document.md
├── document.json
├── routing_manifest.json
├── chart_tasks.jsonl
├── document_result.json
├── combined_result.md
├── run_summary.json
├── pages/
├── forms/
├── tables/
├── assets/
└── charts/
```

The three most useful files are:

- `combined_result.md`: readable combined result for review.
- `document_result.json`: detailed machine-readable result with provenance.
- `run_summary.json`: counts, runtimes, scan status, and completion status.

## Form schema note

Interactive digital forms do not depend on `form_schema.json`; their values
come directly from PyMuPDF widgets. The schema is used for a known flattened or
scanned form where labels and values must be reconstructed from OCR text.

For a different scanned form, create another schema rather than editing the
pipeline logic. When no schema is supplied, the script keeps generic
`Label: value` candidates and marks that form result as partial.

## Current limitation

The validated synthetic PDFs contain one page each. The script stores a scan
candidate decision for every page, but `force_full_page_ocr` is enabled only
when every page in the document appears scanned. A real multi-page PDF that
mixes digital and scanned pages should therefore be included in the next real
Government of Canada evaluation phase.
