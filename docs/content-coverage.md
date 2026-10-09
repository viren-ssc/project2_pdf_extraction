# Content coverage and durable model evidence

New documents use `canonical-document-2.1`, Parquet row version
`s1-canonical-row-1.2`, training serializer `canonical-training-text-1.3`.
Detailed coverage remains in `coverage_json`. Six nullable string columns expose
`coverage_version`, `structural_status`, `core_content_status`,
`visual_description_status`, `structured_data_status`, `model_execution_status`
for Parquet filtering without JSON parsing. Row 1.2 readers reject missing or
inconsistent scalars; canonical 2.0 rows have null coverage scalars. Row 1.1 Q2
JSON-only rows remain readable. Existing assembly fields,
work-unit states, tables, forms, asset references and the training-text field remain.

`assembly.status` / `assembly.complete` retain the strict requested-result
completion contract. They are not a training-quality filter. Work-unit state
`complete` means durable processing/publication finished. Neither implies core
content is complete.

The new canonical `coverage` block is authoritative for the separate dimensions:

```json
{
  "version": "content-coverage-1.0",
  "structural_status": "valid",
  "core_content_status": "unknown",
  "visual_description_status": "complete",
  "structured_data_status": "partial",
  "model_execution_status": "complete",
  "page_status_counts": {"complete": 10, "unknown": 1}
}
```

Content dimensions use `complete`, `partial`, `missing`, `unknown`,
`not_applicable`. No requested/eligible items yields `not_applicable`.
Execution uses `complete`, `partial`, `failed`, `not_requested`, counting model
execution outcomes independently of output-quality or selection. Successful
partial OCR or CSV rejection can coexist with execution complete. Per-component
validation and warnings retain the distinction.

Pages have `coverage` with core status, reasons, authoritative source, serialized
element-character counts by kind, existing prose-quality evidence, table-quality
counts, reliable form count and textually represented visual count. Character
counts exclude document separators; they are explanatory metrics, never a
quality threshold. `coverage_evidence` retains blank routing, native-layer
quality, Tesseract acceptance, rotation, formula expectation and routing priority.

The conservative policy in `content_coverage.py` does not reroute or extract:

* Explicit existing blank routing with no canonical content/visual/table/form is
  not applicable. Empty output without this evidence is missing; photo-only
  exclusions unproven blank are unknown.
* Serialized text/structure can be complete when existing quality gates have no
  unresolved issue. Serializer removal, unproved OCR adequacy, rejected Chandra
  fallback, flattened-form relationships and partial reconciliation retain
  uncertainty. Severe cleaning failure or poor/uncertain tables are partial
  when other content remains. Expected formulas without retained formula
  elements are partial/missing.
* Accepted descriptions prove textual representation, not semantic faithfulness.
  Every nonexcluded visual can carry unresolved meaning, including table-like
  or unclassified images. Visual pages therefore remain unknown/partial when
  semantic coverage cannot be established, or missing when no content survives.
  The policy does not guess that prose duplicates a diagram/map/photo.
* Document coverage aggregates page states. Missing alongside represented pages
  yields partial; unresolved unknown alongside otherwise complete pages yields
  unknown. All explicitly blank pages yield not applicable. Fatal assembly
  errors yield core missing. Structural validation still blocks invalid rows.

Each visual has `representation`: description status/reason/language,
structured-data status/reason, semantic kind (known flow-chart class = diagram;
other chart types retain unknown), semantic coverage, image availability,
textual representation (canonical retention), `description_serialized` (actual
training publication), core status/reason, and optional bounded rejected
summary excerpt. `structured_data` retains valid chart data independently of
whether the description is accepted. Invalid CSV is never serialized. Validated CSV can serialize without an accepted
description, including beside an existing Chandra alternative; rejected summaries
do not suppress independently valid data.

Description publication requires compatible successful provenance, the existing
plain-description/refusal/repetition/length validator, publishable language and
nontruncated summary generation. Chart data has independent strict CSV
validation and truncation status. A successful Granite chart summary is retained independently of CSV, while
legacy Granite result remains missing without CSV. For this transition, Granite
chart summaries enter training only with independently valid structured data,
preserving the historical publication gate. A withheld primary Granite summary
does not suppress an existing Chandra alternative. Nonchart descriptions retain
their existing policy. Visual-description coverage measures retained canonical
representation independently of training eligibility. Semantic-faithfulness
validation is a future milestone: format and language gates do not establish
accurate trends, numbers, units, product names or relationships. Wrong-language,
truncated, incompatible and invalid descriptions are retained diagnostically
but not emitted. Existing accepted Chandra alternatives remain possible without
turning a failed Granite request into a successful execution.

Granite `granite.evidence` and page `chandra.evidence` are explicit compact
allowlists: execution status, output quality, warnings, bounded attempt errors,
error category, retryable, validation and attempt count. Granite additionally
retains component statuses and language. Chandra partial/rejected parsed text
has at most a 2,000-character excerpt plus total length/truncation indicator.
Only the last four attempt summaries are retained, with full attempt count.
Prompts, raw HTML, raw HTTP responses and image bytes are excluded. Journals
also retain this evidence; commit passes them to assembly, including terminal
infrastructure failures that never created scratch model output.

`training_text_metadata` includes per-page serialized counts and prose quality,
a compact coverage summary, fallback page numbers, actually serialized described-visual count and
unavailable structured-chart-data count. Diagnostic labels stay outside actual
training text. Canonical tables remain TableFormer-owned; all cells and existing
accept/uncertain/poor signals remain. Native form widget authority and
conservative flattened-form logic are unchanged.

Readers accept legacy row 1.0/canonical 2.0 without inventing coverage. Unknown
versions and inconsistent version pairs fail explicitly. New canonical rows
require coverage evidence and structural validation. Old S1 data is not
rewritten. Consumers must check canonical version and coverage presence; historical
assembly-complete documents cannot be retrospectively certified core-complete.
Migration to a homogeneous row schema requires deliberate reprocessing or null
coverage for legacy canonical documents, not fabricated quality evidence.

Scratch cleanup and work-unit publication/retry states are unchanged. Durable
Parquet JSON fields now retain enough compact evidence for failure audits after
cleanup. Missing detailed historical evidence remains unknown.
