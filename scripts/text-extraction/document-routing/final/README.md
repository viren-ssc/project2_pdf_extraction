# Project 2: PDF Text Extraction and Document Routing Pipeline

## CPU-first OCR routing in final-2.5

The active routing cascade is page-local. Valid native text is retained,
ordinary printed scans receive a 300 DPI Tesseract TSV probe, and Chandra is
reserved for failed quality gates plus formula, handwriting, flattened-form,
and manual routes. Blank and photograph-only pages are excluded before OCR
routing. The bundled `routing-policy-v2.json` is marked `production`, and the
active CLI and SLURM launchers default to enabled Chandra routing.

Extraction retains separate native, raw Docling, raw Tesseract, Chandra HTML,
neutral evaluation, and downstream-cleaned Markdown artifacts. Formula records
retain the model's LaTeX verbatim and canonical Markdown uses `\( ... \)` or
`\[ ... \]`. Finalization uses Chandra prose on selected pages while preserving
CSV-authoritative tables, Docling picture anchors, and PyMuPDF widget values.

New picture tasks use schema `picture-task-2.1` and carry
`expected_output_language` as `en`, `fr`, or `unknown`. Map tasks require 2.1;
readers continue to accept 2.0 chart and photograph tasks for compatibility.
A confidently opposing
Granite response is retried once and withheld if the retry still uses the wrong
language. Unknown language is never silently converted to English.

Use `evaluate_ocr_routing.py` with page labels matching
`data/evaluation/ocr_page_labels.example.jsonl` to produce JSON and CSV routing
reports. Use `markdown_jsonl.py` for an exact JSONL round trip of final Markdown,
including LaTeX backslashes, accents, and page-boundary comments.

## 1. Project overview

Project 2 investigates how to extract reliable text and structured information
from Government of Canada PDF records collected from WARC archives.

The main difficulty is that a file ending in `.pdf` can contain very different
kinds of content:

- Normal digital text
- Image-only scanned pages
- Digital or scanned tables
- Interactive PDF forms
- Flattened or scanned forms
- Charts and graphs
- Mixed pages containing paragraphs, tables, forms, and charts
- Broken, misleading, or invisible text layers
- Non-PDF payloads saved with a `.pdf` filename

The final design does not use one extractor for every document. It first
inspects the PDF, then routes each type of content to the most suitable tool.

```text
WARC record or local PDF
        ↓
Validate the actual payload type
        ↓
PyMuPDF inspection
        ↓
Docling layout, OCR, table, picture, and form processing
  ↓
Chandra for page OCR, handwriting, and forms
Granite Vision for chart, photograph, and geographic map crops
        ↓
Deterministic finalization
        ↓
Markdown, HTML tables, JSON, and compact run metadata
```

The current consolidated pipeline is implemented in:

```text
scripts/text-extraction/document-routing/final/pipeline.py
```

The maintained scale entry point is
`slurm/scale-experiment/submit_chandra_streaming_pipeline.sh`. It submits a
CPU-only controller plus four Chandra A100 services and four Granite A100 services
on gpsc7. Chandra handles page OCR, while Granite handles chart, photograph, and
map crops. Each allocated service loads its model once and attaches directly to
the 1,000-PDF queue after the controller validates all eight service identities.
Historical
Granite and reserved-allocation scripts remain in the repository for result
comparison, but are not launched by this entry point.

The streaming submitter requires the 1,000-PDF manifest and its source root:

```bash
SCALE_PDF_LIST=/path/to/scale-list.txt \
SCALE_PDF_ROOT=/path/to/scale-pdfs \
CPU_CONCURRENCY=unlimited \
CHANDRA_CLIENT_CONCURRENCY=16 \
GRANITE_CLIENT_CONCURRENCY=16 \
VISION_GPU_MEMORY_UTILIZATION=0.90 \
VISION_MAX_NUM_SEQS=16 \
GPU_IDLE_RELEASE_SECONDS=900 \
CHANDRA_MAX_SOURCE_PIXELS=100000000 \
CHANDRA_MAX_INPUT_PIXELS=6291456 \
CHANDRA_MAX_INPUT_EDGE=4096 \
bash slurm/scale-experiment/submit_chandra_streaming_pipeline.sh
```

The two client concurrency settings accept 1 through 32 and are recorded
separately in the experiment configuration. The streaming defaults expose 16
requests per service while vLLM admits up to 16 sequences using its KV-cache
aware scheduler. The 0.90 memory target leaves room for CUDA runtime and
multimodal encoder memory spikes. Set 0.95 explicitly only for a later stress
test after the 0.90 canary is stable.
Compare throughput, latency, retries, and terminal failures before promoting
these maximum-throughput settings beyond experiments.

The controller releases all eight services after 15 idle minutes while CPU
production remains open. Tasks produced during that tail stay durable in the
queue. When new GPU work appears, the controller reacquires the services,
preserves the last model layout, publishes a higher binding generation, and
drains the work. Set `GPU_IDLE_RELEASE_SECONDS=0` to keep services allocated
continuously.

Chandra reads image dimensions before decoding. Images above the source-pixel
ceiling fail deterministically with their dimensions retained. Accepted images
use Chandra's native preparation and then a final aspect-preserving bound before
encoding. Queue attempts retain source and input dimensions, encoded bytes,
decoded pixels, resize policy, request IDs, request timestamps, queue wait,
preprocessing, inference, validation, and output-writing durations. The vLLM
services accept `X-Request-Id`, allowing a queue task attempt to be correlated
with server-side request records.

Configured client concurrency and `max_num_seqs` are ceilings, not evidence of
achieved concurrency. Report logical tasks by unique `task_id`; report attempts
and retries separately. A lower observed peak can result from arrival pressure,
slot imbalance, preprocessing, validation, short requests, or vLLM batching.

The root must be a readable directory. Manifest entries remain relative to it.
The generated multicluster summary includes throughput, latency percentiles,
component timing, makespan, and observed and bottleneck-normalized projections
for 8,000,000 PDFs.

Its current version is:

```text
final-2.5
```

---

## 2. Final routing design

The final routing logic is:

```text
PDF page
  ↓
PyMuPDF native checks + Docling layout detection
  ↓
normal digital page
  → native text from PyMuPDF and Docling

normal scanned page
  → Tesseract OCR through Docling

digital interactive form
  → exact PDF widget extraction with PyMuPDF

scanned or flattened form
  → generic structural form detection + OCR/Docling
  → successful extraction with explicit field-coverage uncertainty
  → prioritized for Chandra only when the page is also a scan candidate and
    has no interactive widgets

table
  → Docling TableFormer
  → canonical CSV
  → embedded HTML table for Markdown display

chart
  → Docling detection and crop
  → Granite Vision chart CSV and summary requests at scale

Granite Vision picture input boundary
  → chart, informative-photograph, and geographic-map crops only
  → never the whole flattened form page merely because it is a form

explicit logo or icon
  → retain classification provenance
  → do not persist the crop or final Markdown placeholder

uncertain or unsupported content
  → preserve the crop, placeholder, available text, and provenance
  → mark the result for review rather than inventing content
```

The main decisions behind this design came from the experiments documented
below.

---

# Part I — Experiment history

## 3. Experiment 1: Understanding WARC files and collecting PDF samples

### 3.1 Initial problem

The source data was stored in compressed WARC archives. A WARC file is not a
folder of PDFs. It is a container of captured web resources. One WARC archive
can contain HTML, JSON, images, PDFs, redirects, metadata, and other payloads.

The first task was therefore not to convert a WARC archive into a PDF. The task
was to:

```text
Open each WARC archive
        ↓
Iterate through WARC records
        ↓
Inspect record metadata and payload bytes
        ↓
Identify likely PDF records
        ↓
Save the raw PDF payload
```

### 3.2 Early scripts

The initial WARC work used scripts such as:

```text
pdf_extractor.py
collect_pdf_samples.py
```

Their purposes were:

- Extract one PDF from a WARC file for a basic proof of concept
- Scan multiple WARC files
- Save PDF candidates
- Open candidates with PyMuPDF
- Categorize samples as digital, scanned, rotated, multilingual, or
  forms/tables
- Reduce duplicated examples so the evaluation set remained manageable

The existing `ssc-dsai-data-curation` WARC reader was also examined because it
used layered content detection based on metadata and payload information.

### 3.3 Result

A curated set of real WARC-extracted PDF candidates was created under:

```text
samples/warc_pdf_samples/all/
```

The later pilot contained 29 original WARC records.

### 3.4 Conclusion and decision

The collection stage must preserve the original record provenance, but file
extensions and HTTP metadata cannot be trusted by themselves. Actual payload
bytes must also be inspected.

The production boundary became:

```text
WARC preprocessing
  → identify and validate the payload
  → pass only a real PDF to the PDF pipeline
```

The PDF extraction pipeline should not be responsible for guessing every
possible archive or container format.

---

## 4. Experiment 2: Baseline PyMuPDF extraction

### 4.1 Goal

PyMuPDF was tested as a fast native-text extractor before adding OCR or layout
models.

The baseline evaluation included synthetic documents representing:

- Clean English digital text
- Clean French digital text
- Bilingual and multi-column text
- Financial tables
- Forms
- Mixed layouts
- Rotated text
- A long 20-page report
- Clean and degraded scans
- A scanned table with checkboxes
- Special characters and small print
- A document with a misleading invisible text layer

### 4.2 Results

PyMuPDF performed well when a PDF had a clean embedded text layer:

- English and French text were extracted well
- Long digital reports were processed quickly
- Rotated digital text could be recovered
- Many special characters were preserved

Important weaknesses were found:

- Image-only scanned documents produced no useful text
- Table structure was flattened into reading-order text
- Form layout relationships were not always preserved
- Multi-column content could be linearized incorrectly
- PyMuPDF trusted embedded text even when it did not match the visible page

The invisible-text-layer sample was especially important. PyMuPDF returned
unrelated hidden text even though different content was visibly displayed.

### 4.3 Conclusion and decision

PyMuPDF was kept as the fast first inspection layer, but it was not selected as
the complete extraction solution.

```text
Use PyMuPDF for:
- native text signals
- page count and geometry
- interactive widgets
- fast digital-page extraction

Do not rely on PyMuPDF alone for:
- scanned pages
- complex layout
- table structure
- chart semantics
- suspicious or invisible text layers
```

---

## 5. Experiment 3: Hybrid PyMuPDF and Tesseract text extraction

### 5.1 Goal

The next experiment added page-level routing between PyMuPDF and Tesseract.

### 5.2 Method

For each page:

```text
Extract native text with PyMuPDF
        ↓
Count non-whitespace characters
        ↓
At least 20 characters?
  ├── Yes → use PyMuPDF text
  └── No  → render the page and run Tesseract OCR
```

The default settings were:

```text
Languages: eng+fra
Rendering: 300 DPI
Tesseract PSM: 3
Native-text threshold: 20 characters
```

### 5.3 Parallel SLURM test

The hybrid workflow used one array task per PDF.

Small test:

```bash
mkdir -p logs/tesseract
chmod +x experiments/tesseract-hybrid/slurm/run_tesseract_array.sh

sbatch \
  --array=0-1%2 \
  experiments/tesseract-hybrid/slurm/run_tesseract_array.sh \
  eng+fra \
  300 \
  2
```

Complete list:

```bash
cd ~/canai_projects/project2_pdf_extraction

PDF_LIST="experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt"
NUM_PDFS=$(wc -l < "$PDF_LIST")
LAST_INDEX=$((NUM_PDFS - 1))

sbatch \
  --array=0-${LAST_INDEX}%5 \
  experiments/tesseract-hybrid/slurm/run_tesseract_array.sh \
  eng+fra \
  300
```

### 5.4 Result

The hybrid method avoided OCR on pages with a usable native text layer while
recovering text from obvious image-only pages.

Its compact summary tracked:

- PyMuPDF page count
- Tesseract page count
- OCR avoidance rate
- Extracted character count
- Runtime and seconds per page
- Empty and failed pages

### 5.5 Limitation

A character threshold cannot detect every bad text layer. A page can contain
more than 20 embedded characters and still have hidden or incorrect text.

### 5.6 Conclusion and decision

The threshold was retained as a useful scan-candidate signal, not as proof that
the native text is correct. Layout analysis and later validation were still
required.

---

## 6. Experiment 4: Controlled document-routing sample

### 6.1 Goal

Real PDFs are difficult to evaluate because their exact expected output is not
always known. A controlled sample pack was created with five matched digital
and scanned pairs:

```text
01_digital_text.pdf      01_scanned_text.pdf
02_digital_table.pdf     02_scanned_table.pdf
03_digital_form.pdf      03_scanned_form.pdf
04_digital_chart.pdf     04_scanned_chart.pdf
05_digital_mixed.pdf     05_scanned_mixed.pdf
```

The digital and scanned versions had the same visible information. The scanned
versions were rasterized and contained no native text or interactive widgets.

Ground truth was stored under:

```text
data/document_routing_sample/ground_truth/
├── page_labels.csv
├── expected_content.json
└── verification_report.json
```

### 6.2 Decision

All major extraction methods would first be validated on these controlled
pairs before being applied to real WARC samples.

---

## 7. Environment and shared-cache decision

### 7.1 Problem

Installing Docling in the existing environment changed packages such as
Transformers, Hugging Face Hub, and `fsspec`, which conflicted with existing
DataTrove dependencies.

### 7.2 Final environments

```text
canai-rag
  → PyMuPDF, Tesseract-related tools, and existing Project 2 dependencies

canai-docling
  → Docling 2.115.0, layout models, TableFormer, and OCR processing

canai-granite-v100
  → PyTorch, Transformers, Granite Vision, and V100 GPU inference
```

The Granite environment uses `torch.float16` on V100 GPUs.

The environments share the configured model cache through:

```bash
source "$HOME/shared_cache_env.sh"
```

The intended shared Hugging Face cache is:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/huggingface
```

### 7.3 Conclusion and decision

The final workflow keeps the tools in separate environments and runs the same
pipeline script in four separate stages. Heavy imports are performed lazily
inside the stage that needs them.

---

## 8. Experiment 5: Digital table extraction with Docling

### 8.1 Input

```text
02_digital_table.pdf
```

### 8.2 Method

```text
Docling layout detection
        ↓
TableFormer structure recognition
        ↓
CSV export
```

OCR was disabled because the PDF contained native text.

### 8.3 Result

```text
Pages: 1
Tables detected: 1
Pictures detected: 0
Runtime: 14.20 seconds
```

Manual verification found:

```text
Table detected correctly: Yes
Rows and columns correct: Yes
Cell values correct: Yes
```

### 8.4 Conclusion and decision

Docling/TableFormer was selected for digital table detection and extraction.
The structured CSV was more reliable than reading-order text.

---

## 9. Experiment 6: Scanned table extraction

### 9.1 Input

```text
02_scanned_table.pdf
```

### 9.2 Method

```text
Tesseract full-page OCR
        ↓
Docling layout detection
        ↓
TableFormer reconstruction
        ↓
CSV export
```

The installed Docling version did not support the newer `OcrMode` example that
was initially attempted. The compatible configuration was:

```python
TesseractCliOcrOptions(
    lang=["eng", "fra"],
    force_full_page_ocr=True,
)
```

### 9.3 Result

The scanned-table CSV was compared against the verified digital-table CSV.

```text
Tables detected: 1
Cell exact-match rate: 1.0
Accuracy: 100%
OCR errors: 0
Cell-placement errors: 0
```

### 9.4 Conclusion and decision

Docling plus Tesseract was selected for clean scanned tables. The result also
showed that tables should be retained in a structured format instead of only as
plain text.

---

## 10. Experiment 7: Digital and scanned forms

### 10.1 Digital form with standard Docling

Input:

```text
03_digital_form.pdf
```

Docling recovered most visible words, but labels, values, and checkbox states
were not connected correctly. The PDF stored labels, values, and widget objects
in an order that did not match the visual layout.

Result:

```text
Text recovery: mostly successful
Structured field-value relationships: weak
Checkbox semantics: weak
```

### 10.2 Scanned form with Docling and OCR

Input:

```text
03_scanned_form.pdf
```

OCR read the visible page rather than the internal PDF object order. It
preserved label-value order and checkbox markers such as:

```text
[x] Digital inclusion
[ ] Environmental sustainability
[x] Youth services
```

Result:

```text
Expected form values recovered: 10 of 10
Accuracy: 100%
```

### 10.3 Digital interactive widgets with PyMuPDF

PyMuPDF directly inspected the AcroForm widgets and extracted:

- Field name
- Field label
- Field type
- Field value
- Checkbox state
- Bounding box

Result:

```text
Native widgets found: 10
Correct fields: 10 of 10
Accuracy: 100%
```

### 10.4 Conclusion and decision

```text
Digital interactive form
  → PyMuPDF widgets

Scanned or flattened form
  → OCR + Docling
```

An early experiment reconstructed one known flattened template from a supplied
schema. That approach was removed from the production pipeline because a
heterogeneous corpus cannot know form templates before extraction.

The original form detector also used fixed terms such as `applicant`. This was
rejected because arbitrary forms can use different terminology and languages.
The final generic form detector instead uses layout signals:

- Interactive widgets
- Checkbox markers
- Short `label: value` lines
- Empty labelled fields
- Fill-in lines
- High short-line ratio
- Low long-paragraph ratio

General extraction reports whether processing succeeded separately from
whether exhaustive field coverage is knowable. Generic forms therefore use
`status: success` with `field_completeness: unknown`.

---

## 11. Experiment 8: Chart detection with Docling

### 11.1 Goal

The chart tests examined whether Docling could detect a chart region and
recover its semantic values.

### 11.2 Result

Docling's picture classifier identified the synthetic chart crop with roughly
99.8% chart-class confidence. The crop and classification were useful, but the
normal document output did not reliably reconstruct the exact series values
and relationships.

### 11.3 Conclusion and decision

Docling was kept as the chart detector and crop generator, but not as the final
chart-value extractor.

```text
Docling
  → detect picture
  → classify chart candidate
  → save crop
```

---

## 12. Experiment 9: Granite Vision for chart semantics

### 12.1 Method

The detected chart crop was sent to Granite Vision using chart-specific tasks.
The model produced:

- Structured chart data
- A natural-language chart summary

### 12.2 Result

On the controlled digital and scanned charts, Granite recovered the expected
months and percentage values exactly. For example, the line chart values were:

```text
January   68%
February  72%
March     76%
April     81%
May       84%
June      87%
```

### 12.3 Conclusion and decision

Granite was selected for Docling-detected chart, photograph, and map crops. Charts
produce CSV and factual summaries. Photographs produce grounded descriptions.
Maps produce grounded geographic summaries of visible labels, legends, scale,
orientation, boundaries, symbols, and spatial relationships without inferring
missing geography.
Logos and icons are excluded.

It is not run on every page. When `picture_tasks.jsonl` is empty, the GPU job
exits immediately. `chart_tasks.jsonl` remains for older chart-only workers.

A larger multimodal model such as Qwen could be tested later for especially
uncertain pages, but it was not added to the production path.

---

## 13. Experiment 10: Unified MVP pipeline

### 13.1 First integration

The first integrated version used separate Python files:

```text
inspect_pdf.py
process_docling.py
process_charts.py
finalize_output.py
```

and separate dependent SLURM jobs:

```text
CPU inspection/extraction
        ↓
GPU chart processing
        ↓
CPU finalization
```

It was tested on:

```text
05_digital_mixed.pdf
05_scanned_mixed.pdf
```

Each mixed sample contained normal document text, one table, and one chart.

### 13.2 Result

The integration successfully created:

- PyMuPDF inspection data
- Docling Markdown and JSON
- Table CSV files
- Chart crops and Granite outputs
- Form candidates
- One combined Markdown file
- One machine-readable document result
- One compact run summary

### 13.3 Form reconstruction patches

The first MVP only marked unknown flattened forms as candidates. Additional
form reconstruction work added:

- Readable form output
- Structured JSON form output
- General form candidates with explicit field-coverage uncertainty

### 13.4 Conclusion and decision

The multi-script design worked, but it was harder to maintain. The logic was
consolidated into one `pipeline.py` file with four subcommands while still
using separate environments and jobs.

---

## 14. Experiment 11: Final consolidated pipeline

The consolidated script introduced four commands:

```text
inspect
extract
charts
finalize
```

### 14.1 `inspect`

Runs in `canai-rag` and uses PyMuPDF to:

- Validate that the PDF opens
- Count pages
- Extract native text signals
- Identify scan candidates
- Extract interactive form widgets

### 14.2 `extract`

Runs in `canai-docling` and uses Docling/Tesseract to:

- Extract native and OCR text
- Detect page layout
- Export tables to CSV
- Detect and crop pictures
- Classify informative picture candidates
- Generate typed `picture_tasks.jsonl` and chart-only `chart_tasks.jsonl`
- Detect generic form candidates
- Preserve unknown field completeness separately from extraction status

### 14.3 `charts`

Runs in `canai-granite-v100` and:

- Loads Granite only when informative picture tasks exist
- Processes chart, informative photograph, and geographic map crops
- Writes chart data, grounded picture summaries, and runtime metadata

### 14.4 `finalize`

Runs in `canai-docling` and:

- Merges all stage outputs
- Writes `document_result.json`
- Writes `combined_result.md`
- Writes `training_text.md`
- Writes `run_summary.json`
- Reports completion, routing, and runtime information

### 14.5 Decision

One readable Python entry point was easier to understand and audit, while four
subcommands still respected the separate environment requirements.

---

## 15. Experiment 12: Real 29-record WARC pilot

### 15.1 Pilot set

The original list is stored in:

```text
data/warc_pilot/pdf_list.txt
```

It contains 29 original WARC record filenames.

The validated direct-PDF list is stored in:

```text
data/warc_pilot/valid_pdf_list.txt
```

It contains 25 actual PDFs.

### 15.2 Parallel design

The pilot used three corresponding SLURM arrays:

```text
CPU array
  inspect + extract
        ↓ aftercorr
GPU array
  process charts for the matching PDF
        ↓ aftercorr
Finalize array
  merge results for the matching PDF
```

Chosen maximum concurrency:

```text
CPU array:      16 tasks at once
GPU array:       2 tasks at once
Finalize array: 16 tasks at once
```

The CPU worker requested four CPUs per task. Sixteen simultaneous CPU tasks
therefore matched the approved maximum of 64 requested CPUs.

### 15.3 Result

Twenty-five records were processed as direct PDFs. Four CPU tasks failed before
Docling extraction because the files were not PDFs at all.

The four records were:

```text
489f1884840f_warc_pdf_489f1884840f.pdf
ba103a71469a_warc_pdf_ba103a71469a.pdf
fdb848815937_warc_pdf_fdb848815937.pdf
ff42c466f67d_warc_pdf_ff42c466f67d.pdf
```

Binary inspection showed:

```text
First bytes: 50 4b 03 04
Signature:   PK
Actual type: ZIP archive
```

Each ZIP contained or appeared to contain a PDF member. The failures were not
OCR failures and were not damaged-PDF failures. They were input-type failures
caused by ZIP archives saved with `.pdf` filenames.

The corresponding GPU jobs remained pending as:

```text
DependencyNeverSatisfied
```

because their matching CPU tasks had failed.

### 15.4 Uppercase extension issue

An early valid-list generator used:

```python
glob("*.pdf")
```

Linux matching is case-sensitive, so it accidentally excluded:

```text
b38e8348eaa0_TP14636E.PDF
ccd157753c16_TP13705F.PDF
```

The list temporarily contained 23 rather than 25 files.

The corrected method reads every filename from the original 29-record manifest
and checks the payload signature, independent of extension case.

### 15.5 Conclusion and decision

```text
Original WARC records: 29
Direct readable PDFs:  25
ZIP container records:  4
```

The original 29-record manifest is retained for provenance. A separate
25-record valid list is used for the PDF arrays.

Future WARC preprocessing must use actual payload signatures, not only the
filename or declared MIME type.

The PDF pipeline should also record a structured `invalid_pdf` status rather
than crashing when input validation fails.

---

## 16. Experiment 13: VLM verification of extracted tables

### 16.1 Why it was tested

In a real WARC PDF, table column labels appeared incorrect in the Markdown
preview. The first assumption was that Docling/TableFormer had assigned labels
to the wrong columns.

A test was created that sent every Docling table crop to Granite twice:

```text
Table image → Granite HTML
Table image → Granite JSON
```

The selected PDF was:

```text
344fcb320826_liberal_2009.pdf
```

Docling detected 18 tables.

### 16.2 Runtime result

After about ten minutes, only four tables had completed:

```text
HTML results:       4
JSON results:       4
Comparison reports: 4
```

This was approximately 2.5 minutes per table and suggested roughly 45 minutes
for one 18-table PDF.

### 16.3 Decision

Automatic VLM table verification was rejected as too expensive for WARC-scale
processing.

A second idea was to make only one request per table:

```text
Table image + Docling CSV
        ↓
Granite returns corrected CSV
```

Before running this broadly, the CSV itself was inspected closely.

---

## 17. Experiment 14: Finding the real table problem

### 17.1 CSV inspection

The Docling CSV was accurate. For example:

```csv
,2009 $,2008 $
Assets,,
Current assets,,
Cash and cash equivalents,"3,155,074","802,304"
```

A normal CSV parser also preserved the three columns correctly.

### 17.2 Markdown rendering failure

The pipe-style Markdown header was:

```markdown
|  | 2009 $ | 2008 $ |
```

In the VS Code Markdown preview, the dollar signs activated math processing.
The sequence between the two dollar signs included the pipe separator:

```text
$ | 2008 $
```

The renderer therefore displayed `2009 $ | 2008 $` as one cell.

Attempts to escape the dollar sign with:

```text
&#36;
\$
```

still failed in that renderer.

### 17.3 Working solution

The CSV was converted to an HTML table embedded inside the Markdown file:

```html
<table>
  <thead>
    <tr>
      <th></th>
      <th>2009 &#36;</th>
      <th>2008 &#36;</th>
    </tr>
  </thead>
  ...
</table>
```

This displayed all three columns correctly.

### 17.4 Final conclusion and decision

The extraction was correct. The visible error was caused by Markdown rendering,
not TableFormer.

The final table policy became:

```text
Docling CSV
  → canonical structured table

CSV-derived HTML
  → stable human-readable display inside Markdown

VLM table correction
  → not used
```

The final pipeline now:

1. Keeps every `tables/*.csv` file unchanged.
2. Generates a matching `tables/*.html` file.
3. Replaces Docling pipe tables with CSV-derived HTML in document order.
4. Writes `document_with_html_tables.md`.
5. Uses that corrected document in `combined_result.md`.
6. Keeps the original `document.md` for debugging.

---

# Part II — Current production pipeline

## 18. Current repository structure

```text
project2_pdf_extraction/
├── data/
│   ├── document_routing_sample/
│   │   ├── pdfs/
│   │   └── ground_truth/
│   └── warc_pilot/
│       ├── pdf_list.txt
│       ├── recovered_pdf_list.txt
│       └── valid_pdf_list.txt
├── samples/
│   └── warc_pdf_samples/
│       ├── all/
│       └── recovered_from_zip/
├── scripts/
│   ├── evaluation/
│   ├── warc-extraction/
│   └── text-extraction/
│       └── document-routing/
│           ├── unified/
│           └── final/
│               ├── pipeline.py
│               ├── README.md
│               └── validate_pdf_manifest.py
├── experiments/
│   └── tesseract-hybrid/
├── slurm/
│   ├── final/
│   │   ├── run_final_cpu.sh
│   │   ├── run_final_gpu.sh
│   │   ├── run_final_finalize.sh
│   │   └── submit_final_pipeline.sh
│   └── warc-pilot/
│       ├── run_warc_pilot_cpu_array.sh
│       ├── run_warc_pilot_gpu_array.sh
│       ├── run_warc_pilot_finalize_array.sh
│       ├── submit_warc_pilot_arrays.sh
│       └── refinalize_warc_html.sh
├── logs/
└── outputs/
```

Generated outputs and logs should normally remain excluded from Git.

---

## 19. What each current file does

### 19.1 Data and manifests

#### `data/warc_pilot/pdf_list.txt`

The immutable pilot manifest containing all 29 original WARC record filenames.
It includes the four ZIP containers because they are part of the original
sample and are important provenance findings.

#### `data/warc_pilot/valid_pdf_list.txt`

The 25 records whose payload bytes contain a valid PDF signature. This is the
list used by the PDF job arrays.

#### `data/document_routing_sample/ground_truth/*`

Expected page routes, form fields, table values, chart values, and verification
information for the synthetic matched samples.

### 19.2 Main Python pipeline

#### `scripts/text-extraction/document-routing/final/pipeline.py`

The complete production logic. It exposes four workflow stages plus one
persistent-service variant:

```text
inspect  → PyMuPDF
extract  → Docling/Tesseract
charts   → historical local Granite comparison stage
granite-service → historical persistent Granite comparison stage
finalize → deterministic merge and HTML-table rendering
```

It also contains:

- Widget normalization
- Scan-candidate signals
- Generic form-layout detection
- General schema-free form reconstruction
- Table CSV export
- CSV-to-embedded-HTML conversion
- Markdown table replacement
- Chart task creation and result merging
- Page-quality feature calculation and selective Chandra task creation
- Page-boundary preservation guards for Chandra replacement
- Output metadata and completion checks

#### `scripts/text-extraction/document-routing/final/README.md`

This detailed experiment record and operational guide for the current final
pipeline.

#### `scripts/text-extraction/document-routing/final/validate_pdf_manifest.py`

Validates manifest entries by checking the payload for a literal PDF signature
and writes separate valid and invalid reports.

---

### 19.3 Single-PDF SLURM scripts

#### `slurm/final/run_final_cpu.sh`

Runs on the standard CPU partition. It:

1. Removes an old output folder for the same run name.
2. Runs `inspect` with `canai-rag`.
3. Runs `extract` with `canai-docling`.

Typical resources:

```text
Partition: standard
Account: ssc_dsai
CPUs: 2
Memory: 7 GB
```

#### `slurm/final/run_final_gpu.sh`

Runs on the GPU target selected by the submitter, V100 on GPSC5 by default or
A100 on GPSC7 when `GPU_TARGET=a100`. It:

1. Checks `picture_tasks.jsonl`, with a fallback to `chart_tasks.jsonl`.
2. Exits immediately when no informative pictures exist.
3. Runs `charts` using `canai-granite-v100` for charts, photographs, and maps.

The expected GPU allocation is:

```text
Partition: gpu_v100
Account: ssc_dsai__gpu_v100
GPU: 1 V100
CPUs: 4
```

Check that the script uses the approved GPU account before submission.

#### `slurm/final/run_final_finalize.sh`

Runs the lightweight `finalize` stage on the CPU partition. It creates the final
JSON and Markdown outputs, including HTML tables.

#### `slurm/final/submit_final_pipeline.sh`

Historical user-facing wrapper for one PDF. It submits:

```text
CPU job
  +-- afterok --> Granite picture job
  +-- afterok --> optional Chandra job in enabled mode
                       |
                       +-- all required jobs --> Finalize job
```

Shadow mode is the default and records Chandra selections without submitting
the optional Chandra job. Enabled mode requires `GPU_TARGET=a100` and a healthy
`CHANDRA_MODEL_ENDPOINT`. The submitter prints all submitted job IDs and the
output folder.

---

### 19.4 WARC pilot array scripts

#### `slurm/warc-pilot/run_warc_pilot_cpu_array.sh`

Reads one filename from the valid PDF list using `SLURM_ARRAY_TASK_ID`, builds a
stable run name, and executes the single-PDF CPU worker.

#### `slurm/warc-pilot/run_warc_pilot_gpu_array.sh`

Processes the picture tasks for the corresponding PDF. It should use the same PDF
list and run-name calculation as the CPU array.

#### `slurm/warc-pilot/run_warc_pilot_finalize_array.sh`

Finalizes the corresponding PDF after its GPU task finishes.

#### `slurm/warc-pilot/submit_warc_pilot_arrays.sh`

Submits all three arrays with matching indexes and bounded concurrency. It uses
`aftercorr` so CPU task `N`, GPU task `N`, and finalize task `N` stay connected.

#### `slurm/warc-pilot/refinalize_warc_html.sh`

Re-runs only the lightweight finalization stage for completed outputs. It was
added so table-display changes can be applied without repeating Docling, OCR,
or Granite processing.

---

## 20. Main output files

For one document in a grouped scale run:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs/<run-group>/<run-name>/
├── source.pdf
├── pymupdf_inspection.json
├── document.md
├── document.json
├── document_pages.md
├── document_with_html_tables.md
├── document_with_inline_charts.md
├── document_with_inline_forms.md
├── training_text.md
├── routing_manifest.json
├── routing_decisions.jsonl
├── chandra_tasks.jsonl
├── chart_tasks.jsonl
├── picture_tasks.jsonl
├── document_result.json
├── combined_result.md
├── run_summary.json
├── granite_runtime_<task-file-stem>.json
├── pages/
├── forms/
├── tables/
├── assets/
└── charts/
```

The `assets/` folder contains retained Docling crops. Explicitly classified
logos and icons are recorded in the routing manifest but are not persisted as
assets. Their matched `<!-- image -->` placeholders are removed during
finalization. Unknown and unsupported pictures are retained conservatively.
The SLURM CPU wrapper copies the input to `source.pdf` for provenance. Direct
stage invocations record `source_pdf_copy` only when that file exists.
Use a fresh output folder for each extraction run so assets from an older
pipeline version cannot remain in a rerun.

Active SLURM jobs create run and runtime directories with `umask 0077`. Every
pipeline stage validates its run beneath an explicit trusted root, requires
owner-only permissions, rejects symlinks within the selected run, and atomically
writes maintained outputs without following a target symlink. One submitted CPU task processes one PDF
inside the job's SLURM time and memory allocation. GPU stages reopen the same
owner-only run tree. If results must be shared with a group, copy the completed
artifacts into a separate controlled publication location instead of weakening
the live run directory permissions.

### `pymupdf_inspection.json`

Native text signals, scan candidates, page information, and widget counts.

### `document.md`

Original Docling Markdown. It is preserved for comparison and debugging. Its
pipe tables may render incorrectly in some Markdown viewers.

### `document_with_html_tables.md`

The Docling document with pipe-style tables replaced by HTML tables generated
from the canonical CSV files. This file is useful when reviewing the corrected
Docling document by itself.

### `document_pages.md`

Page-scoped Docling Markdown joined with explicit page-boundary comments. It is
the safe replacement surface for enabled Chandra results. The original
`document.md` remains unchanged for comparison.

### `document_with_inline_charts.md` and `document_with_inline_forms.md`

Progressive deterministic renderings used during finalization. The first adds
successful picture-task chart data and photograph descriptions to the HTML-table
document. The second also places structured forms and is the document body used
by `combined_result.md`. New extractions give every Docling picture a stable,
page-scoped anchor based on Docling reading order. Granite results replace only
the anchor with the same picture identifier, so a missing crop, failed result,
logo, or unsupported picture cannot shift later summaries. If an exact inline
anchor cannot be verified, the summary is retained in an explicit fallback
section at the end of its source page.

### `combined_result.md`

The primary readable final result. It begins with
`document_with_html_tables.md` and also includes routed form, chart, and
photograph results.

### `training_text.md`

The downstream-cleaned Markdown intended for LLM training preparation. It
starts from the document after HTML tables and picture results have
been placed. It inserts a simplified semantic block only for authoritative
PyMuPDF widget forms with usable fields. Generic Docling form blocks are not
inserted again because their source text already remains in the document. It
preserves HTML tables, chart data and summaries, normal document content, and
useful widget values and states. It removes internal placement comments,
unresolved image placeholders, structured debug data, password values, and
known mechanical controls such as Submit, Reset, and Print.

Picture placement quality is reported separately as `picture_placement_status`
in `document_result.json` and `run_summary.json`. `exact` means every successful
vision summary used its identity-bearing inline anchor. `partial` means at least
one successful summary used the source-page fallback.

This cleanup is a deterministic in-memory text pass. It does not run another
model or parse the PDF again. Raw `document.md`, `document.json`, widget data,
and intermediate rendered Markdown remain available for evaluation and audit.
Repeated headers and footers are not removed automatically because flattened
Docling Markdown does not provide reliable page boundaries for that decision.
Password widget values are always redacted. Extracted Markdown and HTML remain
untrusted source data and must not be rendered with unrestricted active HTML or
unsafe URL handling. Finalization rejects training text above 100 million
characters instead of silently truncating document content.

### `document.json`

Docling's machine-readable `DoclingDocument` representation. Page-checkpointed
runs merge page exports back into this standard contract, including rebased
internal references and source page numbers.

### `routing_manifest.json`

The document-level routing record, including page count, detected tables,
charts, forms, and task counts.

### `routing_decisions.jsonl`

One reproducible selective Chandra decision per page, including scan
candidacy, page-local coverage features, reasons, priority, mode, selection,
and submission state. Shadow selections have `selected=true` and
`submit=false`.

### `chandra_tasks.jsonl`

Trusted page-image tasks published only when a Chandra decision has
`submit=true`, which requires enabled mode. Shadow mode records decisions but
does not publish automatic or manually forced page tasks.

### `chart_tasks.jsonl`

One queued picture task per chart crop, retaining its historical filename for
compatibility.

### `picture_tasks.jsonl`

The active typed picture queue. The persistent Granite worker produces canonical
chart CSV, factual chart summaries, and grounded photograph descriptions.
Logos and icons are recorded in the routing manifest but are not queued.

### `document_result.json`

The detailed merged machine-readable result, including forms, chart completion,
table-rendering metadata, and pipeline completion status.

### `run_summary.json`

A compact summary for pilot analysis. It includes source name, pages, table and
chart counts, processing status, and table HTML replacement counts.

### `tables/*.csv`

Canonical structured table data. These files should be treated as the source of
truth for extracted table cells.

### `tables/*.html`

Human-readable display tables generated deterministically from the CSV files.

### `forms/native_widgets.json`

Exact interactive widget information extracted by PyMuPDF.

### `forms/page_*_form.json`

Structured form result for a page.

### `forms/page_*_form_readable.txt`

Readable reconstructed form output.

### `charts/page_*_chart_*/` and `charts/page_*_photograph_*/`

Picture results and runtime metadata. Charts contain canonical CSV plus a
factual summary; photographs contain a grounded description. The source crops
remain under `assets/`.

---

# Part III — Installation and execution

## 21. Validate the current files

From the project root:

```bash
cd ~/canai_projects/project2_pdf_extraction
```

Validate Python:

```bash
DOCLING_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"
PIPELINE="scripts/text-extraction/document-routing/final/pipeline.py"

"$DOCLING_PYTHON" -m py_compile "$PIPELINE"
```

A successful compile prints nothing.

Validate the shell scripts:

```bash
for script in slurm/final/*.sh slurm/warc-pilot/*.sh
do
    echo "Checking $script"
    bash -n "$script" || exit 1
done
```

Check the pipeline version:

```bash
grep -n 'PIPELINE_VERSION' "$PIPELINE" | head
```

Expected:

```text
PIPELINE_VERSION = "final-2.5"
```

---

## 22. Run one PDF from scratch

Example:

```bash
cd ~/canai_projects/project2_pdf_extraction

bash slurm/final/submit_final_pipeline.sh \
  samples/warc_pdf_samples/all/344fcb320826_liberal_2009.pdf \
  warc_test_344fcb320826_liberal_2009
```

The submission wrapper creates three dependent jobs and prints output similar
to:

```text
CPU job:      <job-id>
GPU job:      <job-id>
Finalize job: <job-id>
Output:       .../.cache/project2-final-outputs/warc_test_344fcb320826_liberal_2009
```

### Monitor one submission

```bash
squeue -u "$USER" \
  -o "%.18i %.26j %.12P %.3t %.10M %.6C %.30R"
```

After completion:

```bash
OUTPUT_ROOT="/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs"
cat "$OUTPUT_ROOT/warc_test_344fcb320826_liberal_2009/run_summary.json"
code "$OUTPUT_ROOT/warc_test_344fcb320826_liberal_2009/combined_result.md"
```

---

## 23. Run each stage manually

Set paths:

```bash
cd ~/canai_projects/project2_pdf_extraction
source "$HOME/shared_cache_env.sh"

PROJECT_ROOT="$PWD"
PIPELINE="$PROJECT_ROOT/scripts/text-extraction/document-routing/final/pipeline.py"
PDF="$PROJECT_ROOT/samples/warc_pdf_samples/all/344fcb320826_liberal_2009.pdf"
RUN_NAME="manual_344fcb320826_liberal_2009"
OUTPUT_ROOT="/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs"
OUTPUT_FOLDER="$OUTPUT_ROOT/$RUN_NAME"

RAG_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python"
DOCLING_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"
GRANITE_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-granite-v100/bin/python"
CHECKPOINT_ROOT="$OUTPUT_ROOT/page-checkpoints"

rm -rf "$OUTPUT_FOLDER"
mkdir -p "$OUTPUT_FOLDER"
cp -- "$PDF" "$OUTPUT_FOLDER/source.pdf"
```

### Stage 1: inspect

```bash
"$RAG_PYTHON" "$PIPELINE" inspect \
  --pdf "$PDF" \
  --output-folder "$OUTPUT_FOLDER" \
  --trusted-output-root "$OUTPUT_ROOT" \
  --page-checkpoint-root "$CHECKPOINT_ROOT"
```

### Stage 2: extract

```bash
"$DOCLING_PYTHON" "$PIPELINE" extract \
  --pdf "$PDF" \
  --output-folder "$OUTPUT_FOLDER" \
  --trusted-output-root "$OUTPUT_ROOT" \
  --inspection-json "$OUTPUT_FOLDER/pymupdf_inspection.json" \
  --languages eng fra \
  --page-checkpoint-root "$CHECKPOINT_ROOT"
```

The scale runner sets `CHECKPOINT_ROOT` to the experiment's durable
`page-checkpoints` folder. A retry first validates the source hash, extraction
configuration, schema version, and every artifact hash. It then reuses valid
one-page generations without changing their files or modification times. A
partial or invalid generation remains available for diagnosis, but is never
used as input. PyMuPDF inspection outputs use the same durable root and are
also reused when their source and configuration still match.

After all pages are available, the pipeline merges them in source order and
writes `page_checkpoint_summary.json`. This records how many pages were reused
and reprocessed. The experiment status includes the aggregate counts under
`cpu.page_checkpointing`.

Scale runs publish each page's Granite and Chandra tasks immediately after its
checkpoint generation commits. Reused pages publish through the same
idempotent operation. Task IDs include the source PDF hash, source page,
artifact hash, task type, model, and prompt version, so a CPU retry cannot
duplicate completed GPU work. Empty pages are also declared. The CPU producer
closes only after document merge and form processing succeed, declaring the
authoritative task IDs for every source page. Finalization waits for this
closure and for every declared task to reach a terminal state.

### Stage 3: charts

Run this on a V100 allocation, not directly on the login node:

```bash
"$GRANITE_PYTHON" "$PIPELINE" charts \
  --tasks-jsonl "$OUTPUT_FOLDER/picture_tasks.jsonl" \
  --trusted-output-root "$OUTPUT_ROOT"
```

When there are no informative picture tasks, the stage exits successfully
without loading Granite.

### Stage 4: finalize

```bash
"$DOCLING_PYTHON" "$PIPELINE" finalize \
  --output-folder "$OUTPUT_FOLDER" \
  --trusted-output-root "$OUTPUT_ROOT"
```

The HTML table conversion occurs automatically during this final stage.

---

## 24. Rebuild the valid WARC PDF list

Use the same validator as the WARC submission wrapper. It preserves manifest
order, accepts uppercase extensions because it checks bytes rather than names,
and requires the PDF signature at the beginning of the payload.

```bash
cd ~/canai_projects/project2_pdf_extraction

python scripts/text-extraction/document-routing/final/validate_pdf_manifest.py \
  --input-list data/warc_pilot/pdf_list.txt \
  --pdf-root samples/warc_pdf_samples/all \
  --valid-list data/warc_pilot/valid_pdf_list.txt \
  --invalid-report outputs/warc-pilot/invalid_pdf_report.tsv
```

Expected:

```text
Original records: 29
Valid PDFs: 25
Excluded records: 4
```

---

## 25. Submit the WARC pilot arrays

### 25.1 Normal wrapper command

```bash
cd ~/canai_projects/project2_pdf_extraction

PDF_LIST="$PWD/data/warc_pilot/valid_pdf_list.txt" \
  bash slurm/warc-pilot/submit_warc_pilot_arrays.sh
```

The wrapper should print three array job IDs.

### 25.2 Equivalent low-level submission logic

The submission wrapper is conceptually equivalent to:

```bash
cd ~/canai_projects/project2_pdf_extraction

PROJECT_ROOT="$PWD"
PDF_LIST="$PROJECT_ROOT/data/warc_pilot/valid_pdf_list.txt"
NUM_PDFS=$(wc -l < "$PDF_LIST")
LAST_INDEX=$((NUM_PDFS - 1))

CPU_JOB=$(
  sbatch --parsable \
    --array=0-${LAST_INDEX}%16 \
    --export=ALL,PDF_LIST="$PDF_LIST" \
    "$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_cpu_array.sh"
)

GPU_JOB=$(
  sbatch --parsable \
    --array=0-${LAST_INDEX}%2 \
    --dependency="aftercorr:$CPU_JOB" \
    --export=ALL,PDF_LIST="$PDF_LIST" \
    "$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_gpu_array.sh"
)

FINAL_JOB=$(
  sbatch --parsable \
    --array=0-${LAST_INDEX}%16 \
    --dependency="aftercorr:$GPU_JOB" \
    --export=ALL,PDF_LIST="$PDF_LIST" \
    "$PROJECT_ROOT/slurm/warc-pilot/run_warc_pilot_finalize_array.sh"
)

printf 'CPU array:      %s\n' "$CPU_JOB"
printf 'GPU array:      %s\n' "$GPU_JOB"
printf 'Finalize array: %s\n' "$FINAL_JOB"
```

`aftercorr` links matching array indexes. For example:

```text
CPU task 7 → GPU task 7 → finalize task 7
```

When CPU task 7 fails, GPU task 7 becomes
`DependencyNeverSatisfied`; unrelated indexes can still complete.

### 25.3 Monitor arrays

```bash
squeue -u "$USER" \
  -o "%.18i %.26j %.12P %.3t %.10M %.6C %.30R"
```

Accounting view:

```bash
sacct --starttime today \
  --format=JobID%20,JobName%26,Partition,State%22,ExitCode,Elapsed,AllocCPUS,NodeList
```

Logs:

```bash
find logs/warc-pilot -maxdepth 1 -type f | sort
```

---

## 26. Re-finalize existing results after a display-only change

The HTML-table update does not require rerunning OCR, Docling, or Granite when
CSV outputs already exist.

Submit the helper job:

```bash
sbatch slurm/warc-pilot/refinalize_warc_html.sh
```

Or run finalization directly for one folder:

```bash
DOCLING_PYTHON="/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-docling/bin/python"
OUTPUT_ROOT="/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs"
RUN_FOLDER="$OUTPUT_ROOT/<existing-run-name>"

"$DOCLING_PYTHON" \
  scripts/text-extraction/document-routing/final/pipeline.py \
  finalize \
  --output-folder "$RUN_FOLDER" \
  --trusted-output-root "$OUTPUT_ROOT"
```

This regenerates:

```text
tables/*.html
document_with_html_tables.md
training_text.md
document_result.json
combined_result.md
run_summary.json
```

It preserves the original extraction files, including `document.md` and the
canonical CSV tables.

---

## 27. Validate regenerated HTML table outputs

```bash
python - <<'PY'
import json
import os
from pathlib import Path

output_root = Path(os.environ.get(
    "PROJECT2_OUTPUT_ROOT",
    "/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs",
))
for folder in sorted(output_root.glob("warc_pilot_*")):
    summary_path = folder / "run_summary.json"
    result_path = folder / "document_result.json"
    rendered_path = folder / "document_with_html_tables.md"

    if not all(path.is_file() for path in (
        summary_path,
        result_path,
        rendered_path,
    )):
        continue

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    rendering = result.get("table_rendering", {})

    print(
        folder.name,
        "tables=", summary.get("tables", 0),
        "replaced=", rendering.get(
            "html_tables_replaced_in_document", 0
        ),
        "fallback=", rendering.get(
            "html_tables_appended_as_fallback", 0
        ),
        "unmatched=", rendering.get(
            "unmatched_markdown_table_blocks", 0
        ),
    )
PY
```

For the Liberal 2009 test, the expected table count was 18. A clean result
should have all 18 replaced and no fallback tables.

---

# Part IV — Final conclusions

## 28. What worked best

### Native digital text

```text
PyMuPDF + Docling
```

### Scanned text

```text
Tesseract OCR through Docling
```

### Digital interactive forms

```text
PyMuPDF widgets
```

### Scanned or flattened forms

```text
Docling OCR + generic structural detection
+ field completeness recorded as unknown when it cannot be proven
```

### Tables

```text
Docling/TableFormer → canonical CSV
CSV → deterministic embedded HTML for Markdown
```

### Charts

```text
Docling detection/crop → two persistent Granite Vision services at scale
```

### Large batches

```text
Corresponding CPU, GPU, and finalize SLURM arrays
with scheduler-limited CPU concurrency
```

---

## 29. Approaches that were rejected or limited

### PyMuPDF as the only extractor

Rejected because it cannot OCR scans and can trust misleading hidden text.

### Standard Docling output for interactive digital forms

Rejected for structured form extraction because widget relationships and
checkbox states were weaker than direct PyMuPDF widget access.

### Fixed vocabulary for arbitrary form detection

Rejected because real forms can use different field names, languages, and
terminology.

### Docling alone for chart values

Limited to detection and cropping because semantic value relationships were not
reliably reconstructed.

### VLM verification for every table

Rejected because the observed cost was approximately 2.5 minutes per table in
the first test.

### Pipe-style Markdown as the authoritative table format

Rejected because Markdown rendering extensions could combine correct columns.
CSV is now authoritative and HTML is used for display.

### Trusting `.pdf` extensions

Rejected after four WARC records were found to be ZIP archives.

---

## 30. Current limitations and future work

The pipeline has been validated on controlled samples and a small real WARC
pilot, but additional evaluation is still needed for:

- Low-resolution and heavily degraded scans
- Skewed or rotated scanned tables
- Borderless tables
- Complex merged headers
- Tables spanning several pages
- Handwritten fields
- Stamps and signatures
- Bilingual forms with unusual layouts
- PDFs containing mixed digital and scanned pages
- Bad but non-empty native text layers
- Production-scale compact JSONL output and temporary-workspace cleanup
- Clean end-to-end throughput measurement without infrastructure failures or
  reduced GPU availability
- Broader enabled-mode Chandra validation across representative corpus samples

The active multicluster input-preparation path now safely recovers multiple
valid PDF members from ZIP records and recognizes members by PDF bytes rather
than filename extension. Archive member size, total expansion, member count,
and compression ratio remain bounded. This recovery is implemented, but larger
corpus evaluation is still required.

The production WARC design should eventually write one compact record per PDF
into compressed JSONL shards while retaining source provenance:

- Original WARC record identifier
- Original URI and MIME metadata
- Detected payload signature
- Archive member name when applicable
- Extracted PDF hash
- Page text and structured content
- Routing methods
- Errors and runtime metrics

During the current pilot, detailed per-PDF folders should remain available for
manual review because `pipeline_complete: true` means the stages completed; it
does not prove that every extracted value is accurate.

---

## 31. Final mental model

```text
First validate what the file actually is.
        ↓
Use PyMuPDF for fast native signals and interactive widgets.
        ↓
Use Docling for layout, OCR, tables, pictures, and document structure.
        ↓
Use Granite at scale where visual semantics are necessary: charts, photographs, and maps.
        ↓
Record selective Chandra decisions for difficult pages; submit them only in enabled mode.
        ↓
Preserve Docling pages when Chandra replacement could lose tables, pictures, or forms.
        ↓
Keep tables as CSV and render them deterministically as HTML.
        ↓
Use per-document dependencies for one PDF or durable queues and retries at scale.
        ↓
Preserve provenance and uncertainty instead of silently guessing.
```

A single-document submission stores the same contents directly under
`project2-final-outputs/<run-name>/`. See `docs/storage-layout.md` for the
cluster defaults and supported path overrides.

---

## 32. Legacy compact-shard scale workflow

This earlier workflow remains available for comparison but is superseded by
the multicluster shared-queue workflow documented below. It does not schedule
one GPU task per PDF. CPU extraction finishes first, then
`build_picture_task_shards.py` collects only chart, photograph, and map tasks into a
configurable number of persistent GPU-worker shards. Each GPU worker loads
Granite once and processes many images.

```bash
PDF_ROOT=/path/to/pdfs \
SOURCE_PDF_LIST=/path/to/pdf_list.txt \
RUN_PREFIX=scale_100 \
CPU_CONCURRENCY=16 \
GPU_WORKERS=8 \
GPU_CONCURRENCY=2 \
FINAL_CONCURRENCY=16 \
bash slurm/scale-experiment/submit_scale_experiment.sh
```

Use a new `RUN_PREFIX` for every submission. The shard builder refuses to
overwrite a nonempty shard folder. The submitter first claims a unique
experiment directory, stores immutable input and exact run-folder manifests,
and refuses to submit if any expected output already exists.

`GPU_WORKERS` determines how many task shards and model loads are created.
`GPU_CONCURRENCY` controls the SLURM array throttle and therefore the maximum
number of simultaneous one-GPU workers requested by this workflow. It does not
override account, QOS, partition, priority, or availability limits.

The submitter chunks CPU and finalize arrays with `ARRAY_CHUNK_SIZE`, which
defaults to 1,000. Each committed page publishes GPU work while later pages are
still extracting. After every CPU chunk terminates, each PDF has an independent
status record. The coordinator records missing or failed CPU runs in
`cpu_failures.tsv` and finalizes only producers that are closed and whose
declared GPU tasks are terminal.

Individual picture failures, including missing crops and malformed task lines,
are recorded in failure JSONL files. A valid failed task also receives picture
output metadata. These failures do not stop later tasks in the shard, so
finalization can mark only affected documents incomplete. Task paths are
restricted to the experiment's read-only successful-run list and each run's
`assets/` and `charts/` folders. Task files, task counts, picture bytes, and
decoded pixels have explicit limits.
# Selective Chandra OCR cascade

The active pipeline and scale controller default to `--chandra-routing-mode
enabled`. Enabled mode calculates and stores page decisions in
`routing_decisions.jsonl` and publishes selected Chandra work. `shadow` retains
the decisions without publishing automatic Chandra work, while `off` disables
automatic and shadow decisions. Explicit `--force-chandra-pages` values are
intended for controlled tests.

The 20-character PyMuPDF threshold remains an initial scan signal rather than a
Chandra trigger. Blank and photograph-only pages are excluded. Formula pages,
handwriting, flattened forms, manual overrides, and extraction failures use
their specialized routes. Other printed scans are probed with Tesseract at 300
DPI and evaluated using confidence, completeness, lexicality, suspicious output,
and cross-output agreement.

The bundled `routing-policy-v2.json` is the conservative production policy.
An ordinary Tesseract quality-gate failure can publish a Chandra task only when
the selected policy has `deployment_status: production`.
Specialized and manual routes do not depend on calibrated Tesseract thresholds.
This central check prevents a launcher from accidentally deploying an
uncalibrated ordinary-page policy. Production routing never reads ground truth.

Each run retains these auditable files:

- `routing_decisions.jsonl` uses schema `ocr-routing-2.0` and records the
  page-local evidence needed to audit the decision.
- `chandra_tasks.jsonl` uses schema `chandra-task-2.0` and trusted run-local
  paths.
- `pages/docling-text/` and `pages/markdown/` retain the Docling fallback.
- `chandra/page_NNN/` retains raw HTML, parsed Markdown, attempts, prompt, and
  runtime for submitted pages.
- `assets/manifest.json` records crop hashes, dimensions, classification,
  provenance, scale, routed model, prompt version, and status.

Finalization replaces only successful Chandra page boundaries. A terminal or
missing Chandra result preserves the Docling page, records
`chandra_failed_docling_fallback`, and leaves `pipeline_complete` false.
Interactive PyMuPDF widget values remain authoritative, and Docling CSV remains
authoritative for tables.

Active Granite picture prompts use exact `<chart2csv>` and `<chart2summary>`
user tags with explicit versions and token ceilings. Prompt metadata is stored
with each result. Chandra loads `PROMPT_MAPPING["ocr_layout"]` from the installed package unchanged and
uses 200 DPI, native scale-to-fit metadata, temperature 0, top-p 0.1, a 12,384
token ceiling, and no more than two retries.

## Historical persistent A100 service experiment

On `gpsc7`, the user can submit four independent Chandra replicas and four
independent Granite replicas:

```bash
bash slurm/final/submit_persistent_model_services.sh
```

Each array element requests one 40 GB A100 and loads one complete model. Ready
endpoints are written under `outputs/final-services/<model>/replica-N/`. Sweep
`MAX_NUM_SEQS` through 1, 2, 4, and 8 and retain the highest stable value with
no extraction-quality, repetition, truncation, or OOM regression.

`run_model_queue_worker.sh` consumes a trusted task shard through a selected
endpoint. A production dispatcher should assign each compact shard to the
least-loaded healthy endpoint and retry unacknowledged tasks. Do not discard
overflow candidates. Finalization waits only for terminal tasks belonging to
its own document.

For one enabled PDF run, set `CHANDRA_MODEL_ENDPOINT=host:port` before calling
`submit_final_pipeline.sh`. The launcher defaults to `GPU_TARGET=a100` and
`CHANDRA_ROUTING_MODE=enabled`; either can still be overridden explicitly.
Ordinary quality-gate escalation requires a production policy. For the
multicluster queue, create a plain
text `CHANDRA_ENDPOINT_FILE` containing one ready `host:port` per line, then set
that path with `CHANDRA_ROUTING_MODE=enabled`. The service readiness files use
`host:port<TAB>job_id`; collect only their first fields while the owning jobs
are active. A service removes only its own readiness marker during shutdown.

All model HTTP calls are cluster-local. The launchers add the selected host to
`NO_PROXY` and clear upper- and lower-case HTTP proxy variables after sourcing
the shared environment. The Python clients also use an explicit empty proxy
handler. This prevents vLLM requests and image payloads from entering an HTTP
proxy tunnel.

Finalization reconciles selected Chandra pages by block position. Chandra prose
and equations remain primary, CSV-derived Docling tables stay authoritative,
Docling picture placeholders retain their anchors, and PyMuPDF widget values
remain authoritative. A page is marked `merge_partial`, and the document stays
incomplete, when those blocks cannot be reconciled confidently.

Recommended calibration reporting includes router recall, clean-scan false
escalations, Chandra arrival rate, pages per hour by stage, queue arrival and
service rates, p50 and p90 latency, GPU utilization, failures, repetitions,
truncations, and peak memory. Ground-truth labels stay under evaluation data
and must never be copied into routing policy or extraction inputs.

## Maximum-concurrency CPU execution

The multicluster submitter accepts per-PDF CPU resources without changing GPU,
coordinator, or finalization allocations. CPU concurrency defaults to
`unlimited`, which makes every array element eligible while SLURM enforces
physical capacity, account, QOS, partition, and priority limits. To apply an
explicit cap, set `CPU_CONCURRENCY` to a positive integer:

```bash
CPU_CONCURRENCY=500 \
CPU_CPUS_PER_TASK=1 \
CPU_MEMORY=7G \
bash slurm/scale-experiment/submit_multicluster_experiment.sh
```

The eight persistent A100 service jobs begin with four Chandra workers and four
Granite workers. Optional dynamic rebalancing can reload either model within a
slot without releasing its Slurm allocation. It is disabled by default and is
enabled only with `REBALANCING_MODE=enabled` for a controlled canary. Durable
service generations and switch events preserve the model ID, revision, GPU
UUID, active layout, rollback result, and timing used by each task.

Corpora larger than the site's maximum SLURM array size must be split
into separate immutable manifests and run families. The exact request is stored in
`resource_configuration.json` and copied into `multicluster_summary.json`.
Use `sacct` to compare requested resources with `AllocCPUS`, `MaxRSS`, job
states, start times, and elapsed times.

The recovery workflow now accepts PDFs by bytes, including valid PDF members
inside ZIP containers. It writes an immutable source audit for every requested
record and one normalized document row per unique recoverable PDF. The
coordinator uses that normalized manifest, a durable CPU attempt ledger, exact
experiment job IDs, resource-tier retry batches, replaceable GPU workers, and
leased finalization attempts. It does not replace invalid source records.

Input preparation samples at most 32 evenly spaced pages with PyMuPDF before
the extraction arrays are submitted. It records page count plus estimated scan,
image, and widget counts in `documents.jsonl`, along with the prediction policy
and recommended memory and walltime tiers. The submitter groups each cluster's
initial documents by that profile and uses it for the actual SLURM request. A
pre-inspection failure is retained with its error and falls back to 7 GB and one
hour rather than dropping the document.

After a resource failure, the CPU ledger reads the full durable
`pymupdf_inspection.json` and updates the recorded prediction. OOM retries use
the larger of measured-RSS sizing and the predicted memory tier; timeout
retries use the larger of sequential and predicted walltime tiers.

Retry planning derives node health from immutable attempt records. Two
consecutive node or environment failures place that node in a 30-minute
cooldown, and retry arrays pass active cooldowns to SLURM with `--exclude`.
Within a cluster and resource profile, retries are ordered using page-checkpoint
completion, waiting age, measured attempt duration, and retry count. Each batch
stores the health snapshot and scheduling components used for the decision.

Checkpointed extraction lazily creates one Docling converter and reuses it for
all newly extracted pages in the document. This provides a bounded persistent
converter experiment while leaving fully reused documents and non-checkpointed
CLI runs unchanged.

Use [the HPC scale readiness runbook](../../../../docs/hpc-scale-readiness.md)
for the exact 100-PDF canary, matched 1,000-PDF runs, controlled quality
comparison, and larger-workload gate.

Inspect one run with:

```bash
python scripts/text-extraction/document-routing/final/experiment_status.py \
  --experiment-root /gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests/<run-prefix> \
  --query-slurm
```

`pipeline_success=true` requires every recoverable document, required GPU task,
and finalization command to succeed with `pipeline_complete=true`. A smaller
recoverable set remains fully auditable and reports
`requested_sample_size_met=false`.

## Baseline telemetry

New multicluster experiments append `queue_snapshots.jsonl` every 60 seconds by
default. Set `QUEUE_SNAPSHOT_SECONDS` when submitting an experiment to change
that interval. The chosen interval is preserved in
`resource_configuration.json`. Each snapshot records:

- Pending, active, and terminal chart, photograph, and Chandra OCR tasks.
- Per-model arrival and completion rates.
- Mean observed inference duration and estimated remaining service time.
- Whether CPU producers remain open.
- The current healthy service layout and any recorded model-switch events.
- CPU-terminal and fully usable document counts.

The coordinator writes one forced final snapshot before it exits. A manual
sample can be appended only inside its experiment directory with:

```bash
python scripts/text-extraction/document-routing/final/experiment_status.py \
  --experiment-root <experiment-root> \
  --append-snapshot <experiment-root>/queue_snapshots.jsonl
```

At terminal reporting, `multicluster_summary.json` includes a
`baseline_metrics` section. It reports CPU attempts, runtimes, MaxRSS, failure
causes, retry-duplicated CPU work, GPU task lifecycle counts, queue and
inference durations, per-slot utilization and idle time, model startup time,
GPU and CPU hours per completed PDF, layout history, and queue peaks. The
per-document CSV records `fully_usable_epoch`.

The same terminal report is created once as `baseline_report.json`. Later
reporting runs do not replace that frozen file. Extraction output remains an
observation and is not treated as ground truth.

## Shadow Chandra table recovery

Table recovery is disabled by default. To generate review-only tasks for
CanonicalTables rated `uncertain` or `poor`, pass:

```bash
--table-recovery-mode shadow \
--table-recovery-crop-strategy expanded \
--table-recovery-margin-points 12
```

Shadow mode renders an upright 200-DPI crop from the source PDF, records native
PDF words and Tesseract TSV evidence, and appends typed
`chandra_table_recovery` records to `chandra_tasks.jsonl`. Crops and results
remain under the ignored `.table-recovery` work area and never enter the
semantic asset manifest. Page OCR tasks and table tasks have independent result
schemas and table failures do not affect page replacement or
`pipeline_complete`.

Chandra's packaged `ocr_layout` output is a sequence of top-level
`<div data-label data-bbox>` layout blocks. The worker requests inference, then
parses the output exactly once, so a deterministic parse rejection never causes
another identical request. Each `Table` or `Table-Of-Contents` block is parsed
independently: explicit row and column spans are expanded into canonical
coordinates and empty cells are preserved. Parsing fails closed on incomplete
output, text outside layout blocks, a malformed block, or output without a
table. Several valid table blocks are never merged; they are reported as
review-only parts and are never compared or applied.

Normalized cells keep the source HTML semantics in `source_tag` (`th`/`td`),
`source_section` (`thead`/`tbody`/`tfoot`/`body`), `source_emphasis` (for
example `b`, `u`), and `derived_role` (`column_header`, `row_header`,
`row_section`, `data`). A lone row spanning every column becomes a section,
including a full-width `<thead>` heading; single-column tables have no
sections.

`chandra-table-recovery-result-1.1` adds these fields to table results:

| Field | Meaning |
|---|---|
| `inference_status` | Model/transport outcome before table parsing. |
| `failure_stage` | `inference`, `parser`, or null on success. |
| `failure_detail` | Parser failure summary used by the GPU queue. |
| `table_parse` | `status` (`single_table`, `multi_table`, `no_table_output`, `block_parse_error`, `incomplete_output`, `text_outside_layout_blocks`), `error`, block counts, and `bbox_space`. |
| `table` | Parsed grid only when exactly one table block exists. |
| `table_blocks` | Every parsed table with `block_index`, `reading_order`, `label`, `bbox` (Chandra 0-1000 crop space), `table`, and `table_html`. |
| `context_blocks` | Section-Header, Caption, and Title blocks with their text and boxes. |
| `other_blocks` | Remaining non-table block labels and boxes. |

`table-source-evidence-1.1` keeps every 1.0 field with identical semantics and
adds `native_words` (text, tokens, page-point `box`), confident
`tesseract_words` and separate `tesseract_low_confidence_words` (text, tokens,
confidence, block/paragraph/line/word numbers, `crop_box` in crop pixels, and
`page_box` in page points, null for rotated crops), `tesseract_uncertainty_reasons`,
`coordinate_spaces`, and `routing_signals` with `form_widget_overlap` and
`page_widget_count`. Widget overlap is report metadata only; it does not change
routing.

`table-source-evidence-1.2` puts every box in one frame: upright page points
of the rendered crop (`page.rect`, top-left origin). On rotated pages native
words, drawings, and widgets are read in unrotated PyMuPDF coordinates and
mapped into that frame, which fixes the partial native evidence of earlier
versions. It adds `rulings` and stroked `cell_rectangles` from vector drawings
and a `geometry` block with page size, table box, native/Tesseract box
alignment, and `status` (`ok`, `native_only`, `tesseract_only`,
`alignment_unverified`, `misaligned`, `no_words`). Drawings are extracted once
per page and only for tables already routed to recovery; accepted tables pay
no extra cost.

`TableRecoveryComparator.compare(..., geometry=True)` adds location-aware
proofs (`table_geometry.py`, comparison schema 1.1). Geometry is opt-in and is
currently used only by the offline `geometry-replay` benchmark; the shadow
report still uses the unchanged default comparator. With geometry, native words
are authoritative where present and confident Tesseract words fill uncovered
regions; low-confidence words only mark local uncertain regions, and tokenless
marks lying on drawn rules are ignored. Every non-empty candidate cell must map
uniquely to disjoint source words, otherwise nothing is waived. Proofs only
waive gates that treat the original extraction as truth:

| Proof | Waives |
|---|---|
| `split_row_join`: rows equal the original except label wraps joined inside one drawn cell, with values on the first line | equal-coverage gate |
| `header_band_correction`: at least one original column header lies in the data band, all headers sit above all values, and every value lies under its own header | equal-coverage, header-loss, and value-moved gates |
| `spatial_header_grounding`: missing original headers map to candidate headers or same-column row labels | header-loss gate |
| `localized_uncertainty`: no changed cell touches a low-confidence region | global uncertain-evidence veto |
| `native_text_contradicts_original`: lost non-identifier tokens are absent from native text | token-loss gate |

Geometry adds hard rejects: `cell_order_contradicts_source`,
`row_split_not_source_grounded`, `row_incoherent_with_source`,
`identifier_mismatch` (numbers, dates, money, percentages, and codes must match
the source piece for piece, including sign, currency, and percent; OCR needs
confidence 80), `empty_cell_contains_source_text`, and
`changed_cell_in_low_confidence_region`. All other gates, including unsupported
or duplicated values, empty structure, section and span damage, and lower
coverage or precision, are unchanged. Multi-table results remain review-only.

The comparator fails closed on identity mismatch, missing or uncertain
evidence, ties, unsupported values, token loss, empty structure, section or
span damage, header movement, duplication, and ungrounded added structure. A
passing result is only a recommendation in `table_recovery_shadow_report.json`;
canonical tables and training output remain unchanged. The shadow report also
carries `table_parse`, `context_blocks`, `routing_signals`, and review-only
`candidate_parts`.

The reproducible 23-case benchmark is prepared and reviewed with:

```bash
python scripts/benchmarks/chandra_table_recovery_benchmark.py prepare \
  --source-root <stage3-output-root> --benchmark-root <benchmark-root>
python scripts/benchmarks/chandra_table_recovery_benchmark.py reconcile \
  --benchmark-root <benchmark-root>
python scripts/benchmarks/chandra_table_recovery_benchmark.py report \
  --benchmark-root <benchmark-root>
```

It covers all 11 difficult tables and 12 deterministic accepted controls. The
report command writes `reconciliation_report.json`, `review.md`,
`review/index.html`, a review-label template, and safety counts. Chandra table
recovery is not approved unless human review records zero false accepts.

Stored results can be re-evaluated offline without another GPU run:

```bash
python scripts/benchmarks/chandra_table_recovery_benchmark.py regenerate-evidence \
  --benchmark-root <benchmark-root>
python scripts/benchmarks/chandra_table_recovery_benchmark.py reparse \
  --benchmark-root <benchmark-root>
python scripts/benchmarks/chandra_table_recovery_benchmark.py report \
  --benchmark-root <benchmark-root>
python scripts/benchmarks/chandra_table_recovery_benchmark.py geometry-replay \
  --benchmark-root <benchmark-root>
python scripts/benchmarks/chandra_table_recovery_taxonomy.py \
  --benchmark-root <benchmark-root> --output <taxonomy.json>
```

`regenerate-evidence` rebuilds current-schema evidence from the stored crops
into `artifacts/evidence-<version>/`; it refuses to overwrite and leaves older
evidence untouched. It needs PyMuPDF and Tesseract with `eng` and `fra`.
`geometry-replay` replays each stored output against evidence 1.2 with the
default and the location-aware comparator, scores both against the review
labels separately for weak tables and controls, runs every safety fixture, and
writes `stage5b2_geometry_replay.json`.
`reparse` replays the current worker, parser, and normalizer on each stored
`raw.html`, runs the unchanged comparator with both evidence versions, and
writes `stage5b1_reconciliation.json` with per-layer changes. When that file
exists, `report` adds a Stage 5B-1 section to each case. The taxonomy tool
classifies failures as routing, model, parser, normalizer, or comparator and
scores decisions separately for weak tables and controls, using
`data/evaluation/chandra_table_recovery_stage5_review_labels.json`. Those
labels record raw Chandra quality separately from the normalized candidate and
the downstream stage that failed; `review_status` distinguishes
human-confirmed from provisional labels.

The structure-only Granite fixtures in
`data/fixtures/chandra_table_recovery_granite_structure_only.json` use only
source tokens, so they must be rejected by structural gates; `preflight` and
the unit tests require every variant to be rejected. The geometric fixtures in
`data/fixtures/chandra_table_recovery_granite_geometry.json` add word boxes and
drawn cells: only the genuine split-row joins may be recommended, while row
collapse, row split, value permutation, header swap, section demotion, the
Granite shift, a dropped sign, and a change inside a low-confidence region must
all be rejected. Real Chandra outputs used
by parser tests live in `data/fixtures/chandra_table_recovery_html/`.

After the Stage 5 commit and branch are explicitly approved and pushed, run
the benchmark on HPC from that exact commit:

```bash
SOURCE_ROOT=/gpfs/fs7/ssc/ssc_dsai/.cache/project2-stage3-regression-50/stage3/outputs
BENCH_ROOT=/gpfs/fs7/ssc/ssc_dsai/.cache/project2-chandra-table-stage5/<approved-stage-5-sha>

python scripts/benchmarks/chandra_table_recovery_benchmark.py preflight
python scripts/benchmarks/chandra_table_recovery_benchmark.py prepare \
  --source-root "$SOURCE_ROOT" --benchmark-root "$BENCH_ROOT"
sbatch --parsable --array=0-0 slurm/final/run_chandra_vllm.sh
sbatch --parsable \
  --export=ALL,PROJECT_ROOT="$PWD",BENCHMARK_ROOT="$BENCH_ROOT",CHANDRA_ENDPOINT_FILE="$PWD/outputs/final-services/chandra/replica-0/endpoint.ready" \
  slurm/benchmarks/run_chandra_table_recovery.sh
python scripts/benchmarks/chandra_table_recovery_benchmark.py reconcile \
  --benchmark-root "$BENCH_ROOT"
python scripts/benchmarks/chandra_table_recovery_benchmark.py report \
  --benchmark-root "$BENCH_ROOT"
```

Git synchronizes the code. Crops, evidence, and model output are regenerated
on HPC; source PDFs and prior extraction outputs are not transferred.
