# Unified PDF Processing Pipeline

> Historical implementation: this directory contains the earlier multi-script
> MVP. New production behavior belongs in `../final/pipeline.py`. The legacy
> synthetic evaluator still reads `outputs/unified/eval_*`, so these files are
> retained until evaluation is migrated to the final pipeline.

This pipeline combined the extraction methods tested in Project 2.

## Processing stages

1. **PyMuPDF inspection (`canai-rag`)**

   - Checks native text.
   - Detects scanned-page candidates.
   - Extracts native interactive form widgets.
2. **Docling processing (`canai-docling`)**

   - Extracts document text.
   - Runs OCR where needed.
   - Detects and exports tables.
   - Detects and classifies pictures.
   - Saves chart crops and creates Granite tasks.
3. **Granite chart processing (`canai-granite-v100`)**

   - Runs only when charts were detected.
   - Produces `<chart2csv>` and `<chart2summary>` outputs.
4. **Final merge**

   - Creates one document result, combined Markdown, and run summary.

## First integration tests

```bash
bash slurm/unified/submit_unified_pipeline.sh \
  data/document_routing_sample/pdfs/05_digital_mixed.pdf \
  digital_mixed

bash slurm/unified/submit_unified_pipeline.sh \
  data/document_routing_sample/pdfs/05_scanned_mixed.pdf \
  scanned_mixed
```

## Main outputs

```text
outputs/unified/<run-name>/
├── pymupdf_inspection.json
├── document.md
├── document.json
├── routing_manifest.json
├── chart_tasks.jsonl
├── document_result.json
├── combined_result.md
├── run_summary.json
├── assets/
├── tables/
├── forms/
└── charts/
```

## Current limitation

Automatic semantic extraction from arbitrary flattened or scanned forms is not
fully solved in this MVP. Such pages are marked as form candidates and their
OCR text is preserved. Native interactive forms are extracted directly using
PyMuPDF.
