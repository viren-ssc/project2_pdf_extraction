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
