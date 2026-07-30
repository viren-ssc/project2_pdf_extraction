# Install and test the final pipeline

## 1. Copy the final files

From the project root after extracting this package:

```bash
mkdir -p scripts/text-extraction/document-routing/final
mkdir -p slurm/final

cp final_pdf_pipeline/scripts/text-extraction/document-routing/final/* \
  scripts/text-extraction/document-routing/final/

cp final_pdf_pipeline/slurm/final/* \
  slurm/final/

chmod +x slurm/final/*.sh
```

## 2. Validate syntax

```bash
/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python \
  -m py_compile \
  scripts/text-extraction/document-routing/final/pipeline.py

for script in slurm/final/*.sh
do
    bash -n "$script"
done
```

No output means the syntax checks passed.

## 3. Run one mixed-document smoke test

```bash
bash slurm/final/submit_final_pipeline.sh \
  data/document_routing_sample/pdfs/05_digital_mixed.pdf \
  smoke_final_digital_mixed
```

Monitor it:

```bash
squeue -u "$USER"
```

After all three jobs finish:

```bash
cat outputs/final/smoke_final_digital_mixed/run_summary.json
cat outputs/final/smoke_final_digital_mixed/combined_result.md
```

The expected mixed result contains one table and one completed chart.

## 4. Run a form smoke test

```bash
bash slurm/final/submit_final_pipeline.sh \
  data/document_routing_sample/pdfs/03_scanned_form.pdf \
  smoke_final_scanned_form \
  scripts/text-extraction/document-routing/final/form_schema.json
```

After completion:

```bash
cat outputs/final/smoke_final_scanned_form/run_summary.json
cat outputs/final/smoke_final_scanned_form/forms/page_001_form_readable.txt
```

The expected result contains one successful form, ten fields, and one readable
form page.

## 5. Commit only after the smoke tests pass

```bash
git add \
  scripts/text-extraction/document-routing/final \
  slurm/final

git commit -m "Add final consolidated PDF extraction pipeline"
```

Keep the earlier `unified/` implementation until this final version reproduces
the validated results. It can then be moved into `archive/`.
