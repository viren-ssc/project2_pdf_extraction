# Decisions

## Canonical form training text

Decision: Normalize reliable form information into CanonicalForm and derive
model-facing form text from that structure.

Reason: Interactive PDF fields contain reliable semantic relationships that
should not be flattened into OCR order, while flattened and scanned forms must
preserve uncertainty rather than invent field/value mappings.

Tradeoff: Legacy form and training output remain alongside canonical form
serialization during migration.

## Canonical table training text

Decision: Derive LLM-facing table text from CanonicalTable rather than HTML or
CSV.

Reason: Canonical cell structure preserves header-value relationships, spans,
and roles, while HTML is presentation markup.

Tradeoff: Legacy HTML and CSV temporarily remain during migration for
regression comparison.

## Canonical table quality

Decision: Attach a versioned structural quality assessment to each
CanonicalTable without changing its cells or training-text serialization.

Reason: Dimensions, spans, logical placement, header coverage, and data
occupancy provide deterministic warning and rejection signals without
inventing missing table content or penalizing specialized bilingual text.

Tradeoff: Source-text coverage, semantic or gibberish scoring, and multi-page
table reconstruction remain deferred until independent evidence or explicit
reconstruction support is available.

## Stage 5 shadow Chandra table recovery

Decision: Evaluate Chandra's packaged `ocr_layout` HTML as a shadow-only table
candidate for CanonicalTables rated uncertain or poor. The mode is off by
default and cannot replace canonical cells, serializers, or training text.

Reason: The preceding Granite experiment processed all 11 difficult tables but
produced only one structurally accepted candidate. Human review found that
candidate was a false accept: it invented a fifth column, damaged the
full-width `Respiratory Infections` section, shifted values, and added an empty
row. Structural quality alone was therefore not a safe replacement gate.

Tradeoff: Chandra candidates require exact occurrence identity plus independent
native-word and Tesseract evidence. The conservative comparator recommends the
original on ties, missing or uncertain evidence, model or parser failures, and
every listed structural regression. Approval still requires the 23-case HPC
benchmark and zero human-confirmed false accepted replacements.
