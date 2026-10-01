# Table Extraction Decision

## Overview

One of the goals of the PDF extraction pipeline was to make sure tables are extracted accurately enough to be useful for model training.

We started with **TableFormer through Docling** as our main table extraction method. It worked well for most tables, but some more difficult tables could still have issues with things like complex headers, merged cells, long text, or unusual layouts.

Because of this, we tested whether **Granite Vision** or **Chandra OCR** could be used to recover tables when TableFormer struggled.

## Granite

Granite was the first recovery option we tested.

It could sometimes produce a cleaner-looking table, but we found cases where it changed the structure or information in the original table. This made it difficult to safely trust Granite as an automatic replacement.

For training data, a table that looks cleaner but contains changed information is worse than keeping an imperfect extraction that we know came directly from the document.

Because of this, we decided not to use Granite for table recovery.

## Chandra

Chandra performed better than Granite in many difficult cases.

We ran a larger blinded evaluation where the reviewer only saw the original document and two table outputs without knowing which system produced them.

Out of the 93 tables that could be reviewed:

- Chandra was better in 29 cases.
- The original TableFormer result was better in 10 cases.
- 39 were considered roughly equivalent.
- The remaining cases were either unclear or were not really tables.

This showed that Chandra **can improve difficult tables**.

The problem was deciding automatically when Chandra was actually better.

We built validation rules to compare the two results, but on the larger test they were too conservative in some cases and made one unsafe replacement in another. The validator did not successfully identify any of the cases where the reviewer clearly preferred Chandra.

Chandra was also considerably slower. Processing the 120-table evaluation required more than an hour of GPU time.

## Final Decision

For the production pipeline, we decided to keep **TableFormer as the main and only automatic table extraction method**.

The final flow is:

```text
PDF
 ↓
Docling / TableFormer
 ↓
Structured table
 ↓
Quality check
 ↓
accept / uncertain / poor
 ↓
Canonical document
```

If a table looks unreliable, we do not try to replace it with another model. Instead, we keep the TableFormer extraction and attach a quality rating explaining that the table may be uncertain or poor.

This gives us a much simpler and safer pipeline.

## Why TableFormer Was the Better Production Choice

TableFormer is not perfect, but it gave us the best overall balance for this project:

- It works well for most tables.
- It is much faster than running a large vision model on difficult tables.
- Its results are more predictable.
- It does not require another complicated system to decide whether a replacement is safe.
- Difficult tables can still be identified using quality flags.
- The pipeline stays much smaller and easier to maintain.
- It is much more practical for processing millions of PDFs.

The Granite and Chandra experiments were useful because they helped confirm where TableFormer struggles and what larger vision models can improve. However, the extra complexity, processing cost, and risk of incorrect replacements were not worth adding to the production pipeline.

The experimental recovery code was therefore removed, and Git history keeps the previous work if it ever needs to be revisited.

## Final Table Format

Tables are also no longer treated mainly as CSV or HTML files.

They are stored in the canonical document as structured tables containing information such as:

- cells and their positions;
- column and row headers;
- merged cells;
- section rows;
- table dimensions;
- quality information and reasons.

From this structure, we can generate clean training text without depending on HTML presentation markup.

This leaves us with a simpler final design:

**TableFormer extracts the table, the quality system tells us how much we should trust it, and the canonical document preserves the structure for future training.**
