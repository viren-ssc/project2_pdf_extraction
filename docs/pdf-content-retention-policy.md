# PDF Content Retention Policy

## Purpose

This policy defines which PDF content Project 2 should preserve for future
LLM training and downstream retrieval. The goal is to retain what a document
says, how its parts relate, and where the information came from. The goal is
not to recreate every visual or interactive feature of the original PDF.

This policy guides extraction, cleanup, evaluation, and future pipeline
changes. It does not replace the original PDF, which remains the authoritative
source for visual review.

## Decision classes

Every detected element belongs to one of four classes:

- `KEEP`: Preserve the content and its meaningful structure.
- `SIMPLIFY`: Preserve the meaning, but not presentation or interactive
  behavior.
- `CONDITIONAL`: Preserve the element only when it conveys document meaning,
  status, provenance, or useful context.
- `DISCARD`: Exclude the element from downstream-cleaned training text because
  it is decorative, repetitive, executable, or an extraction artifact.

`DISCARD` applies to downstream-cleaned output. Raw extraction evidence should
remain available when it is needed for auditing, evaluation, or debugging.

## Core rules

1. Preserve semantic content, reading order, document structure, and
   relationships between elements.
2. Preserve uncertainty. Do not infer missing words, field values, chart
   values, or relationships that the source does not support.
3. Keep English and French source content in its original language. Do not
   translate proper names, chart labels, field labels, or other source text as
   part of extraction.
4. Keep raw extraction, neutrally normalized evaluation text, and stronger
   downstream-cleaned text as separate representations.
5. Preserve page boundaries and source provenance even when page numbers and
   repeated source labels are removed from readable training text.
6. Preserve structured data in a machine-readable representation. Markdown is
   a readable view, not the only source of truth.
7. Never execute PDF JavaScript, actions, attachments, or other active content
   during extraction.

## Content decisions

### Text and document structure

| Element                      | Decision        | Retained representation                                                      |
| ---------------------------- | --------------- | ---------------------------------------------------------------------------- |
| Document title               | `KEEP`        | Text and title role                                                          |
| Headings and subheadings     | `KEEP`        | Text, hierarchy, and reading order                                           |
| Body paragraphs              | `KEEP`        | Text, paragraph boundaries, reading order, and page reference                |
| Ordered and unordered lists  | `KEEP`        | Item text, order, nesting, and list type                                     |
| Captions                     | `KEEP`        | Text and relationship to the table, figure, chart, or image                  |
| Footnotes and endnotes       | `KEEP`        | Note text and link to the referring content when recoverable                 |
| Citations and bibliography   | `KEEP`        | Citation text and section structure                                          |
| Appendices                   | `KEEP`        | The same content rules used for the main document                            |
| Sidebars and callouts        | `KEEP`        | Text and semantic role such as note, warning, example, or definition         |
| Equations and formulas       | `KEEP`        | Formula, number, surrounding definitions, and explanation                    |
| Table of contents            | `SIMPLIFY`    | Heading hierarchy and destinations; deduplicate repeated heading text        |
| PDF bookmarks                | `SIMPLIFY`    | Bookmark hierarchy and destinations when useful for navigation or structure  |
| Page numbers                 | `SIMPLIFY`    | Store as metadata, not as paragraph text                                     |
| Repeated headers and footers | `CONDITIONAL` | Keep meaningful identifiers, dates, classifications, and section labels once |
| Decorative or empty text     | `DISCARD`     | No downstream-cleaned representation                                         |

### Tables

Tables are semantic structures, not formatted blocks of text.

| Element                                   | Decision     | Retained representation                                           |
| ----------------------------------------- | ------------ | ----------------------------------------------------------------- |
| Table title and caption                   | `KEEP`     | Text and relationship to the table                                |
| Column and row headers                    | `KEEP`     | Header text and scope                                             |
| Data cells                                | `KEEP`     | Cell text and row/column position                                 |
| Merged cells                              | `KEEP`     | Spans and the relationships they express                          |
| Units, source notes, and table footnotes  | `KEEP`     | Text and relationship to relevant cells or the full table         |
| Visual borders, shading, and font styling | `SIMPLIFY` | Retain only when needed to infer grouping or header relationships |
| Empty layout cells                        | `DISCARD`  | Omit unless emptiness is a meaningful value                       |

CSV remains authoritative for extracted table cells. Structured JSON should
retain table placement, captions, headers, spans, units, notes, confidence,
and source references. Embedded HTML is only the Markdown display form.

### Forms and interactive controls

Form values and selection states can be document content even when interface
mechanics are not.

| Element                                        | Decision     | Retained representation                                          |
| ---------------------------------------------- | ------------ | ---------------------------------------------------------------- |
| Field label and filled value                   | `KEEP`     | Label, value, field type, and page reference                     |
| Blank field                                    | `KEEP`     | Label and an explicit blank state                                |
| Checkbox or radio option                       | `KEEP`     | Option label and selected, unselected, or uncertain state        |
| Dropdown                                       | `KEEP`     | Label and selected value; available choices only when meaningful |
| Form instructions and validation requirements  | `KEEP`     | Instruction text and relationship to the field or section        |
| Button with meaningful linked content          | `SIMPLIFY` | Label, purpose, and safe destination when recoverable            |
| Submit, reset, print, and navigation mechanics | `DISCARD`  | No executable behavior or visual control representation          |
| Button shape, color, hover state, and styling  | `DISCARD`  | No downstream-cleaned representation                             |
| PDF JavaScript and automatic actions           | `DISCARD`  | Record existence as security metadata if needed; never execute   |

A blank form can still be useful training material because its labels,
instructions, sections, and allowed choices express domain knowledge.

### Charts, diagrams, maps, and figures

| Element                                       | Decision    | Retained representation                                                     |
| --------------------------------------------- | ----------- | --------------------------------------------------------------------------- |
| Chart title, axes, units, legends, and labels | `KEEP`    | Source-language text and structural roles                                   |
| Explicit chart values                         | `KEEP`    | Grounded values and series/category relationships                           |
| Chart summary                                 | `KEEP`    | Conservative factual description with uncertainty when needed               |
| Diagram or flowchart                          | `KEEP`    | Labels, nodes, connections, direction, caption, and grounded description    |
| Informative map                               | `KEEP`    | Labels, legend, scale or units, caption, and grounded spatial relationships |
| Photograph or illustration                    | `KEEP`    | Caption, nearby explanation, available alt text, and a grounded description |
| Decorative image                              | `DISCARD` | No downstream-cleaned representation                                        |

Chart and photograph images must continue to come from Docling's detected
picture crop at `images_scale=2.0`. Chart-classified and photograph-classified
crops may enter the typed Granite queue. Logos and icons must remain excluded.
Descriptions must not invent obscured labels, unprinted values, identities,
locations, dates, relationships, demographic details, or causal claims. Any
uncertainty must be stated explicitly.

### Links, annotations, and embedded content

| Element                                    | Decision        | Retained representation                                                                          |
| ------------------------------------------ | --------------- | ------------------------------------------------------------------------------------------------ |
| Hyperlink                                  | `KEEP`        | Anchor text and destination when safely recoverable                                              |
| Official annotation or substantive comment | `CONDITIONAL` | Text, author or role if present, date, and target content                                        |
| Incidental reviewer markup                 | `DISCARD`     | Exclude unless review history is explicitly in scope                                             |
| Embedded attachment                        | `CONDITIONAL` | Filename, media type, relationship, and extraction status; process separately only when in scope |
| Audio or video                             | `CONDITIONAL` | Caption, transcript, description, and metadata when present; discard controls                    |
| Three-dimensional content or animation     | `CONDITIONAL` | Available explanatory text and a note that non-static content exists                             |

### Identity, status, and visual artifacts

| Element                                      | Decision        | Retained representation                                                     |
| -------------------------------------------- | --------------- | --------------------------------------------------------------------------- |
| Government wordmark or organization logo     | `SIMPLIFY`    | Organization identity once when it is not otherwise clear                   |
| Meaningful watermark                         | `KEEP`        | Status such as Draft, Confidential, Cancelled, or Approved                  |
| Signature block                              | `CONDITIONAL` | Printed name, role, date, and stated approval status                        |
| Handwritten signature image                  | `SIMPLIFY`    | Record that a signature is present; do not perform biometric interpretation |
| Stamp or seal                                | `CONDITIONAL` | Legible text, date, issuing body, and status                                |
| Decorative borders, backgrounds, and shapes  | `DISCARD`     | Preserve only structural relationships derived from them                    |
| Crop marks, scanner noise, and blank margins | `DISCARD`     | No downstream-cleaned representation                                        |

### Hidden, duplicated, and uncertain content

| Element                                            | Decision        | Retained representation                                                                |
| -------------------------------------------------- | --------------- | -------------------------------------------------------------------------------------- |
| Hidden OCR or native text matching visible content | `SIMPLIFY`    | Use as extraction evidence without duplicating visible text                            |
| Hidden text conflicting with visible content       | `CONDITIONAL` | Preserve both as raw evidence, prefer supported visible content, and flag the conflict |
| Duplicate text from overlapping extraction methods | `DISCARD`     | Keep one supported downstream copy and retain method-level raw evidence                |
| Illegible or low-confidence text                   | `KEEP`        | Best supported transcription with uncertainty and location metadata                    |
| OCR noise and isolated artifacts                   | `DISCARD`     | Remove only from downstream-cleaned text after preserving raw output                   |

## Output requirements

### Readable Markdown

Markdown should contain the document's readable semantic sequence:

- titles, headings, paragraphs, and lists;
- readable tables rendered from canonical CSV data;
- form labels, values, and selection states;
- chart or figure captions and grounded descriptions;
- notes, citations, and meaningful document-status text.

It should omit repeated interface controls, decorative elements, duplicate
headers and footers, raw object geometry, and executable behavior.

### Structured JSON

The structured result should preserve information that Markdown cannot express
reliably:

- source document identifier, URI, WARC path, WARC record identifier, archive
  member, and content hash when available;
- page number, bounding region or placement, element type, and reading order;
- extraction method, pipeline version, routing decision, runtime, and errors;
- raw text, neutrally normalized text, and downstream-cleaned text;
- confidence, uncertainty, competing readings, and review status;
- heading hierarchy and relationships between captions, notes, fields, tables,
  charts, figures, and their source regions;
- table cells, headers, spans, units, notes, and canonical CSV path;
- form field types, values, options, and selection states;
- chart data, labels, units, description, crop provenance, and model metadata.

Missing values must be represented as missing, blank, illegible, or uncertain
as appropriate. They must not be silently filled with guessed content.

## Training-text defaults

For general LLM training, include content that teaches facts, language,
instructions, relationships, or document structure. Exclude content that only
recreates the PDF viewer or visual design.

Personal information, security classifications, copyright restrictions, and
dataset licensing require separate governance decisions. Extraction should
preserve source evidence by default; this policy does not by itself authorize
all extracted content for model training.

## Review rule

When an element does not clearly fit this policy, default to preserving it in
structured raw output, excluding it from downstream-cleaned training text, and
marking it for review. A later policy decision can remove content safely, but
discarded source meaning cannot be reconstructed reliably.
