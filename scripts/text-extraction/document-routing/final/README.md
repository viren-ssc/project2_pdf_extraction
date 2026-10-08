# Project 2: Design notes and experiment history

This file records how the extraction design was reached. The production
workflow (WARC -> work units -> extraction/models -> CanonicalDocument ->
Parquet/TAR) is described in the repository `README.md`, `slurm/README.md`,
and `docs/storage-layout.md`. Commands, file names, and scale workflows
mentioned below are historical unless they appear there.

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

The hybrid workflow used one array task per PDF. Its scripts were removed from
the working tree and remain available through Git history.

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
exits immediately.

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
- Generate typed `picture_tasks.jsonl`
- Detect generic form candidates
- Preserve unknown field completeness separately from extraction status

### 14.3 `charts`

Runs in `canai-granite-v100` and:

- Loads Granite only when informative picture tasks exist
- Processes chart, informative photograph, and geographic map crops
- Writes chart data, grounded picture summaries, and runtime metadata

### 14.4 `finalize`

Runs in `canai-docling` and:

- Assembles all stage outputs with `document_assembly.py`
- Writes `canonical_document.json` (training text from `canonical_training.py`)
- Writes the minimal compatibility `run_summary.json`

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
2. Builds canonical table records from the Docling table cells.
3. Serializes tables into training text without Markdown or HTML.
4. Keeps the original `document.md` for debugging.

---
