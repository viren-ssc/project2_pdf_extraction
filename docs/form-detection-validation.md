# Conservative form handling review

Reviewed baseline: `96197d1`, now on `master`. Implementation branch:
`conservative-form-detection`. These commands are for manual HPC execution
after the user authorizes a commit and pushes that branch.

## Policy and audit

`forms.analyze_form_structure` remains the single detection policy owner.
Native widgets are direct evidence. Flattened candidates require two explicit
checkbox lines, two short labels with underscore fill regions, or at least
three short colon label/value lines constituting 60 percent of page lines.
Labels are limited to 40 characters and five words; colon values to eight words.
Colon-only evidence is rejected when a detected table is present. Table-overlap
text, ordinary Docling titles/section headings, and legal/list prefixes are excluded.
Empty labels, arbitrary short lines, isolated underscores, dots, and dashes do
not establish a form. Candidate score/confidence remain diagnostic metadata.
Routing manifests record `flattened-form-conservative-1.1`; training metadata
records serializer version `canonical-training-text-1.1`.

The first HPC extraction check at `c00fd88` rejected all three synthetic controls:
Docling collapsed each page's lines into a single space-separated text block,
and labelled the fill-line block as a section heading. Detection now restores
existing PyMuPDF line breaks only when a single Docling text region exactly
matches the complete native page text after case-sensitive whitespace
normalization. Other pages keep the original conservative rules. A restored
heading can contribute explicit checkbox/fill controls, but never colon-only
field evidence. Table filtering still applies. No labels or values are inferred.

Detected table regions suppress evidence when they cover at least half of a
text region in the same coordinate system. Text without comparable geometry is not used
as independent evidence on a page with table boxes. Explicit controls outside
table boxes can still establish a form. This filtering affects detection only;
it never removes text or table cells from extraction or training.

Policy consumers and owners:

| Responsibility | Functions |
|---|---|
| Candidate detection | `forms.analyze_form_structure`, `forms.overlaps_table` |
| Checkbox interpretation | `CHECKBOX_PATTERN`, `is_checkbox_line`, `checkbox_state`, `checkbox_label` |
| Page-level classification | `pipeline.run_docling_extraction`, `ocr_routing.classify_page` |
| Routing | `ocr_routing.route_page`, `compute_complexity_score`, `pipeline.picture_routing_decision` |
| Native widget inspection/structuring | `inspection.inspect_widget`, `forms.structure_native_widgets`, `run_form_processing` |
| Canonical forms | `canonical_document.build_canonical_forms`, `_canonical_native_fields`, `_canonical_native_field` |
| Training | `canonical_document.serialize_canonical_form`, `canonical_training.form_training_text`, `build_training_text` |
| Reading order | `document_assembly.form_top`, `insert_form_element`, `assemble_document` |

The detector runs after Docling extraction and table export. Its decision does
not choose the initial native-text/full-page OCR mode or change TableFormer.
For scanned candidates it can select the form/handwriting page class and
Chandra routing. It also affects form coverage/complexity and chart suppression
in Granite routing. `run_form_processing` consumes the recorded decision.
Assembly adds form-result requirements; failed required model/form results can
make assembly incomplete. Flattened canonical fields stay empty and unreliable;
their form elements remain excluded from training because page text is retained.

Native training deduplication uses case-sensitive complete-element equality
after whitespace normalization and prose cleaning, plus strict containment of
the normalized text box in the widget rectangle on the same page. It applies
only to text widgets on unrotated pages whose inspected and Docling dimensions
agree exactly. Missing geometry/dimensions, rotated pages, partial or
different text, passwords, buttons, checkbox/radio fields do not deduplicate.
Canonical fields and page prose remain intact. Form element metadata records
`duplicate_native_field_ids`. The Parquet schema is unchanged.

## Inspection package replay

The ZIP was read directly, without copying or committing source PDFs. The local
detector replay used PyMuPDF page text and actual widget counts. Training replay
used the supplied canonical elements and forms. This is not a new Docling or
model run; fresh task generation and routing require the HPC procedure below.

| Sample | Old classification | New detector replay | Training replay | Expected routing |
|---|---|---|---|---|
| `07_form_flattened_63a5eb1cb686` | Flattened, score 4 | Non-form | Unchanged, 888 characters | Digital native text retained |
| `08_form_flattened_ce2c9691d8f7` | Flattened, score 4 | Non-form | Unchanged, 4545 characters | Digital native text retained |
| `09_form_flattened_ee2b6fc54e8f` | Flattened, score 4 | Non-form | Unchanged, 3303 characters | Digital native text retained |
| `10_form_native_9d1d77160636` | Native | Native | Unchanged, blank widget | Existing Chandra route expected unchanged |
| `11_form_native_e43ad5f85f8b` | Native | Native | 1342 to 1076 characters; three repeated entries omitted | Existing Docling route expected unchanged |
| `12_form_native_252fdb8d2659` | Native on two pages | Native on two pages | Unchanged, blank widgets | Existing Chandra routes expected unchanged |

The treaty triggers were two colon headings plus prose ending in a colon.
The CIHR trigger was two colon-bearing research titles plus the short-line
bonus. None had checkbox evidence, and none had a detected canonical table.
The CIHR content therefore also needs protection independent of table detection.

## Pull and focused tests

Run from the HPC login node. Source archives are never needed by this procedure.

```bash
cd /home/vib000/canai_projects/project2_pdf_extraction
git status --short
# Stop if there are local changes before switching branches.
git fetch origin
if git show-ref --verify --quiet refs/heads/conservative-form-detection; then
    git switch conservative-form-detection
else
    git switch --track origin/conservative-form-detection
fi
git pull --ff-only origin conservative-form-detection
git log --oneline -5
git merge-base --is-ancestor 96197d1 HEAD
source "$HOME/shared_cache_env.sh"
cd scripts/text-extraction/document-routing/final
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python \
  -W ignore -m unittest test_form_processing test_form_serialization \
  test_document_assembly.NativeFormDuplicateTests test_canonical_document
```

Baseline checks:

```bash
cd /home/vib000/canai_projects/project2_pdf_extraction/scripts/text-extraction/document-routing/final
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python \
  -m unittest test_s1_pipeline
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python \
  -W ignore -m unittest discover -p 'test_*.py'
python3 -m pyflakes $(ls *.py | grep -v '^test_')
```

The two historical `validate_output_tree` GPFS permission errors are known
environment failures. Compare their names and traces before treating them as
regressions. The laptop's Windows temporary-directory errors are separate.

## Nine-document extraction check

Keep these variables in the same shell. Copy the inspection ZIP from the laptop
to the printed test-root path using your usual file transfer tool. All new files
belong under this GPFS cache root, never under a protected WARC root.

```bash
cd /home/vib000/canai_projects/project2_pdf_extraction
source "$HOME/shared_cache_env.sh"
umask 0077
export FORM_REVIEW_ROOT="/gpfs/fs7/ssc/ssc_dsai/.cache/project2-form-review-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$FORM_REVIEW_ROOT/inputs" "$FORM_REVIEW_ROOT/references" "$FORM_REVIEW_ROOT/reports"
printf 'Copy s1_inspection_package.zip to %s/s1_inspection_package.zip\n' "$FORM_REVIEW_ROOT"
export PY=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python
export CLI=scripts/text-extraction/document-routing/final/warc_pipeline.py
```

After the ZIP is present, materialize only the six named form samples and add
three tiny flattened controls. ZIP data is evaluation-only, never extraction truth.

```bash
"$PY" - <<'PY'
import hashlib, json, os, zipfile
from pathlib import Path
import pymupdf
root = Path(os.environ['FORM_REVIEW_ROOT'])
with zipfile.ZipFile(root / 's1_inspection_package.zip') as archive:
    samples = sorted({Path(n).parent.as_posix() for n in archive.namelist()
                      if '_form_' in n and n.endswith('/source.pdf')})
    assert len(samples) == 6, samples
    for sample in samples:
        pdf = archive.read(sample + '/source.pdf')
        (root / 'inputs' / (Path(sample).name + '.pdf')).write_bytes(pdf)
        identity = hashlib.sha256(pdf).hexdigest()
        (root / 'references' / (identity + '.json')).write_bytes(
            archive.read(sample + '/parquet_row.json'))
controls = {
    'control_colons': 'Name: Ada Lovelace\nDepartment: Computing\nLocation: Ottawa',
    'control_checkboxes': '[x] Approved\n[ ] Declined\nName: Ada Lovelace',
    'control_fill_lines': 'Name: __________\nDate: __________\nCity: __________',
}
for name, text in controls.items():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 80), 'Application\n' + text, fontsize=12)
    doc.save(root / 'inputs' / (name + '.pdf'))
    doc.close()
PY
"$PY" "$CLI" --root "$FORM_REVIEW_ROOT/run" discover \
  --label form-review --plain-files --input "$FORM_REVIEW_ROOT/inputs"
"$PY" "$CLI" --root "$FORM_REVIEW_ROOT/run" plan \
  --generation 1 --shards 'discovery/*/*.jsonl' --unit-size 20
ls "$FORM_REVIEW_ROOT/run/units" > "$FORM_REVIEW_ROOT/units.txt"
sbatch --parsable --clusters=gpsc8 --array=0-0 \
  --export=ALL,S1_ROOT="$FORM_REVIEW_ROOT/run",UNITS_FILE="$FORM_REVIEW_ROOT/units.txt",STAGES=cpu,EXTRACT_WORKERS=2 \
  slurm/s1/run_s1_unit.sh
```

Wait for CPU completion; check `squeue -M gpsc8 -u "$USER"` and the returned job
with `sacct -M gpsc8 -j JOB_ID --format=JobID,State,ExitCode`. Inspect task counts
and classifications before starting models:

```bash
"$PY" "$CLI" --root "$FORM_REVIEW_ROOT/run" status
"$PY" - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['FORM_REVIEW_ROOT']) / 'run'
for path in sorted((root / 'scratch').rglob('routing_manifest.json')):
    manifest = json.loads(path.read_text())
    print(path.parent.name)
    for page in manifest['pages']:
        print(page['page_number'], 'form=', page.get('form_candidate'),
              'class=', page.get('page_class'), 'routes=', page.get('routes'),
              'evidence=', page.get('form_analysis'))
for path in sorted((root / 'units').glob('*/models/*.tasks.jsonl')):
    print(path, 'tasks=', len(path.read_text().splitlines()))
PY
```

For model kinds with tasks, submit the existing production launcher. Wait for
both jobs to finish before assembling; use `squeue -M gpsc7` and `sacct -M gpsc7`.

```bash
sbatch --parsable \
  --export=ALL,S1_ROOT="$FORM_REVIEW_ROOT/run",UNITS_FILE="$FORM_REVIEW_ROOT/units.txt",MODEL_KIND=chandra \
  slurm/s1/run_s1_models.sh
sbatch --parsable \
  --export=ALL,S1_ROOT="$FORM_REVIEW_ROOT/run",UNITS_FILE="$FORM_REVIEW_ROOT/units.txt",MODEL_KIND=granite \
  slurm/s1/run_s1_models.sh
```

Assemble and validate canonical documents into review artifacts while retaining
scratch. This exercises production assembly/training without committing units
or publishing a dataset. It does not recreate the deleted finalization pipeline.

```bash
"$PY" - <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, 'scripts/text-extraction/document-routing/final')
from document_assembly import assemble_document, validate_document
root = Path(os.environ['FORM_REVIEW_ROOT'])
for manifest in sorted((root / 'run/scratch').rglob('routing_manifest.json')):
    folder = manifest.parent
    doc = assemble_document(folder)
    validate_document(doc)
    target = root / 'reports' / doc['document_id']
    target.mkdir(exist_ok=True)
    (target / 'canonical_document.json').write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    (target / 'training_text.txt').write_text(doc['training_text'], encoding='utf-8')
    routing = json.loads(manifest.read_text())
    summary = {
        'document_id': doc['document_id'], 'assembly': doc['assembly'],
        'forms': [{'page': f['page_number'], 'reliable': f['uncertainty']['structure_reliable'],
                   'fields': len(f['fields'])} for f in doc['forms']],
        'pages': doc['pages'],
        'detections': [{'page': p['page_number'], 'candidate': p.get('form_candidate'),
                        'analysis': p.get('form_analysis')} for p in routing['pages']],
        'native_duplicates': [e for e in doc['elements'] if e.get('duplicate_native_field_ids')],
    }
    reference = root / 'references' / (doc['document_id'] + '.json')
    if reference.exists():
        old = json.loads(reference.read_text())
        summary['training_unchanged'] = doc['training_text'] == old['training_text']
        summary['native_fields_unchanged'] = [f['fields'] for f in doc['forms']
            if f['uncertainty']['structure_reliable']] == [f['fields'] for f in old['forms']
            if f['uncertainty']['structure_reliable']]
        summary['old_pages'] = old['pages']
        summary['old_tables'] = old['tables']
    (target / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(target, summary['forms'], doc['assembly']['status'])
PY
```

Read `reports/*/summary.json`, `canonical_document.json`, and `training_text.txt`.
Expect no forms in samples 07-09 and unreliable forms with empty fields in the
three controls. Samples 10-12 must retain native fields, selected states,
password redaction, and viewer filtering. Compare old/new page class, final text
source, Chandra acceptance, Granite results, tables/cells, and assembly status.
Only the three duplicate native entries in sample 11 should disappear from
training. Exact whitespace differences from fresh extraction should be reviewed
before calling them content loss. A missing model result is an incomplete test,
not proof of a form regression. Preserve the test root for review.

## Remaining risks

Sparse flattened forms and forms whose labels/values are separate text items
may be missed. Dense short colon lists without detected table/list structure,
or repeated square markers used as bullets, can still resemble forms. Table
boxes covering genuine controls can suppress detection. Native duplication
persists when geometry is absent, rotated, slightly outside the widget, or text
is split across elements. These conservative misses preserve page content.

## Follow-up after collapsed-control correction

After an authorized commit/push, pull the updated `conservative-form-detection`
branch and rerun the focused tests above. The focused command including
`ChandraParsingTests` now contains 42 tests. Reuse the prepared nine PDFs under
`/gpfs/fs7/ssc/ssc_dsai/.cache/project2-form-validation/inputs`, but use a fresh
run directory to avoid changing the previous run or skipping extracted units:

```bash
cd /home/vib000/canai_projects/project2_pdf_extraction
source "$HOME/shared_cache_env.sh"
export FORM_REVIEW_ROOT=/gpfs/fs7/ssc/ssc_dsai/.cache/project2-form-validation
export PY=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python
export CLI=scripts/text-extraction/document-routing/final/warc_pipeline.py
export FORM_RERUN_ROOT="$FORM_REVIEW_ROOT/run-lines-$(date +%Y%m%d-%H%M%S)"
"$PY" "$CLI" --root "$FORM_RERUN_ROOT" discover \
  --label form-review --plain-files --input "$FORM_REVIEW_ROOT/inputs"
"$PY" "$CLI" --root "$FORM_RERUN_ROOT" plan \
  --generation 1 --shards 'discovery/*/*.jsonl' --unit-size 20
ls "$FORM_RERUN_ROOT/units" > "$FORM_REVIEW_ROOT/units-lines.txt"
sbatch --parsable --clusters=gpsc8 --array=0-0 \
  --export=ALL,S1_ROOT="$FORM_RERUN_ROOT",UNITS_FILE="$FORM_REVIEW_ROOT/units-lines.txt",STAGES=cpu,EXTRACT_WORKERS=2 \
  slurm/s1/run_s1_unit.sh
```

After CPU completion, inspect the new manifests using `FORM_RERUN_ROOT` as the
root. Expect three rejected real false positives, three native detections, and
three flattened controls. Inspect `signals.native_lines_restored`, form evidence,
selected text source, and model tasks. Only then run the existing model and
assembly checks against this new root. Use a fresh reports directory alongside
it so the original reports are preserved.
