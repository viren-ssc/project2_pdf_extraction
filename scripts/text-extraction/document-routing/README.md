# Table, Form, and Widget Extraction Tests

## Overview

This folder contains the first set of experiments for extracting structured information from PDF documents.

The main goal was to test how well different methods work on:

- Digital tables
- Scanned tables
- Digital interactive forms
- Scanned forms
- PDF form widgets such as text fields and checkboxes

The tests were completed using small synthetic PDF samples so that the expected results were already known. This made it easier to check whether the extracted values were correct.

The main tools used were:

- **Docling 2.115.0**
- **Tesseract OCR**
- **PyMuPDF**
- **Python**
- **SLURM**

---

## Test Files

The sample files used in these experiments are located in:

```text
data/document_routing_sample/pdfs/
```

The main files tested were:

```text
02_digital_table.pdf
02_scanned_table.pdf
03_digital_form.pdf
03_scanned_form.pdf
```

The matching ground-truth information is stored in:

```text
data/document_routing_sample/ground_truth/
```

The digital and scanned versions contain the same visible information. This allowed us to compare the extraction results fairly.

---

# Environment Setup

Two separate Conda environments were used.

## `canai-rag`

This environment contains the existing Project 2 tools, including:

- PyMuPDF
- Tesseract-related code
- DataTrove
- Existing PDF extraction scripts

## `canai-docling`

This environment was created specifically for Docling.

It contains:

- Docling
- Docling layout models
- TableFormer
- Other Docling dependencies

The environments were separated because Docling installed newer Hugging Face and Transformers packages that conflicted with DataTrove in `canai-rag`.

The final setup was:

```text
canai-rag
    → PyMuPDF and existing Project 2 scripts

canai-docling
    → Docling table and OCR experiments
```

Both environments can still use the same shared model cache.

---

# Shared Model Cache

The Docling models were downloaded to:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/docling/models
```

The Hugging Face cache is located at:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/huggingface
```

This prevents each user or Conda environment from downloading duplicate model files.

---

# Test 1: Digital Table Extraction

## Input

```text
02_digital_table.pdf
```

This PDF contains:

- Embedded digital text
- A clearly structured table
- No OCR requirement

## Method

Docling was configured with:

```python
do_ocr=False
do_table_structure=True
```

The table was detected using Docling's layout and table-structure models.

The extracted table was saved as:

```text
outputs/document-routing/docling-digital-table/table_1.csv
```

## Result

```text
Pages: 1
Tables detected: 1
Pictures detected: 0
Runtime: 14.20 seconds
```

The extracted CSV was manually checked against the visible table.

### Final result

```text
Table detected correctly: Yes
Rows and columns correct: Yes
Cell values correct: Yes
```

The digital table extraction worked successfully.

---

# Test 2: Scanned Table Extraction

## Input

```text
02_scanned_table.pdf
```

This PDF contains the same table as the digital version, but the page is stored as an image.

It contains no usable embedded text.

## Method

The scanned table was processed using:

```text
Tesseract full-page OCR
        ↓
Docling layout detection
        ↓
Docling table-structure recognition
        ↓
CSV export
```

The Docling configuration used:

```python
do_ocr=True
do_table_structure=True
```

Tesseract was used with:

```text
eng
fra
```

The extracted scanned table was automatically compared with the already verified digital table CSV.

## Result

```text
Tables detected: 1
Cell exact-match rate: 1.0
```

A score of `1.0` means every extracted cell matched the verified digital-table result.

### Final result

```text
Table shape correct: Yes
Cell values correct: Yes
OCR errors: 0
Cell-placement errors: 0
Accuracy: 100%
```

The scanned table extraction also worked successfully.

---

# Table Test Summary

| Input         | Method                  | Table detected |                     Accuracy |
| ------------- | ----------------------- | -------------: | ---------------------------: |
| Digital table | Docling without OCR     |            Yes | Manually verified as correct |
| Scanned table | Tesseract OCR + Docling |            Yes |              100% cell match |

## Main table conclusion

Docling worked well for both clean digital and clean scanned tables.

For digital tables, OCR was not needed.

For scanned tables, Tesseract first recovered the text and Docling reconstructed the rows and columns.

These results are promising, but they only represent a clean synthetic table. More difficult tables still need to be tested, including:

- Borderless tables
- Rotated tables
- Low-resolution scans
- Tables with merged cells
- Tables with multi-level headers
- Tables with handwritten content
- Tables with faded or damaged text

---

# Test 3: Digital Form with Docling

## Input

```text
03_digital_form.pdf
```

This PDF contains:

- Text labels
- Filled text fields
- Checkboxes
- Ten interactive PDF widgets

## First method

The digital form was first processed using standard Docling parsing with OCR disabled.

## What worked

Docling captured most of the visible text, including:

- Field labels
- Field values
- Category names
- Project description

## What did not work

The label-value relationships were not preserved correctly.

For example, the output placed several labels together and then placed several values together:

```text
Applicant name
Organization
Reference number
Application date

Avery Chen
North River Community Lab
CIG-2026-0417
2026-07-28
```

The words were present, but the structure was harder to understand.

Docling also did not preserve the checkbox states properly in the digital form output.

## Why this happened

A digital interactive form does not always store information in the same order that it appears visually.

The PDF may internally store:

```text
All labels
All values
All widgets
```

as separate objects.

Docling extracted the page text, but it did not automatically connect each interactive widget with its nearby label.

## Conclusion

Standard Docling parsing was not the best method for extracting semantic field-value information from this digital interactive form.

---

# Test 4: Scanned Form with Docling and OCR

## Input

```text
03_scanned_form.pdf
```

This file contains the same visible form as the digital version, but the full page is stored as an image.

## Method

The scanned form was processed using:

```text
Tesseract full-page OCR
        ↓
Docling document layout processing
        ↓
Markdown and JSON output
```

## What worked

The scanned output preserved the visible reading order better than the digital Docling output.

For example:

```text
Applicant name
Avery Chen

Organization
North River Community Lab
```

The checkbox states were also preserved in Markdown-style form:

```text
[x] Digital inclusion
[ ] Environmental sustainability
[x] Youth services
```

## Why the scanned version looked better

OCR reads the visible page image rather than the internal PDF object order.

It could therefore see:

```text
Label
Value below the label
Checkbox beside the category
```

This allowed the scanned output to preserve the visual relationships better.

## Result

The scanned Docling output successfully recovered all ten expected form values.

```text
Scanned Docling form accuracy: 100%
```

---

# Test 5: Digital Form Widget Extraction with PyMuPDF

Because standard Docling did not preserve the digital form structure well, PyMuPDF was tested on the same digital form.

## Method

PyMuPDF directly accessed the PDF form widgets:

```python
widgets = list(page.widgets() or [])
```

For each widget, it extracted information such as:

```text
Field name
Field label
Field type
Field value
Checkbox state
Bounding box
```

## Example text field

```json
{
  "field_name": "applicant_name",
  "field_type": "Text",
  "field_value": "Avery Chen"
}
```

## Example checked checkbox

```json
{
  "field_name": "category_digital",
  "field_type": "CheckBox",
  "field_value": true
}
```

## Example unchecked checkbox

```json
{
  "field_name": "category_environment",
  "field_type": "CheckBox",
  "field_value": false
}
```

## Result

```text
Native widgets found: 10
Digital widget accuracy: 100%
```

All ten expected fields were extracted correctly.

The PyMuPDF widget output was also compared with the scanned Docling result.

```text
Digital PyMuPDF widget accuracy: 100%
Scanned Docling accuracy: 100%
```

---

# Form Test Summary

| Input        | Method                   | Main result                                                |                                    Accuracy |
| ------------ | ------------------------ | ---------------------------------------------------------- | ------------------------------------------: |
| Digital form | Standard Docling parsing | Text captured, but structure and checkbox states were weak | Not suitable for structured form extraction |
| Scanned form | Tesseract OCR + Docling  | Labels, values, and checkbox states preserved              |                                        100% |
| Digital form | PyMuPDF widgets          | Direct structured fields and checkbox values               |                                        100% |

---

# Problems Encountered and Fixes

## Problem 1: Dependency conflicts in `canai-rag`

Installing Docling inside `canai-rag` changed packages such as:

- `huggingface-hub`
- `transformers`
- `fsspec`

This caused conflicts with DataTrove.

### Fix

A separate environment was created:

```text
canai-docling
```

Docling tests now use `canai-docling`, while existing PyMuPDF and DataTrove work remains in `canai-rag`.

---

## Problem 2: Docling was not found inside the SLURM job

The first Docling SLURM test failed with:

```text
ModuleNotFoundError: No module named 'docling'
```

### Cause

The SLURM job was using a Python interpreter that did not have Docling installed.

### Fix

The SLURM scripts were updated to use the exact interpreter:

```text
/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-docling/bin/python
```

After this change, the job correctly reported:

```text
Docling version: 2.115.0
Docling import inside SLURM: successful
```

---

## Problem 3: `OcrMode` import failed

The scanned-table script first used:

```python
from docling.datamodel.pipeline_options import OcrMode
```

This caused:

```text
ImportError: cannot import name 'OcrMode'
```

### Cause

The example was based on a newer Docling API, but the installed version was:

```text
Docling 2.115.0
```

That version does not use the newer `OcrMode.FULL_PAGE` setting.

### Fix

The OCR configuration was changed to:

```python
TesseractCliOcrOptions(
    lang=["eng", "fra"],
    force_full_page_ocr=True,
)
```

This worked correctly with Docling 2.115.0.

---

## Problem 4: PyMuPDF was missing from `canai-docling`

The widget-comparison script failed with:

```text
ModuleNotFoundError: No module named 'pymupdf'
```

and:

```text
ModuleNotFoundError: No module named 'fitz'
```

### Cause

PyMuPDF was already installed in `canai-rag`, but the comparison job was using `canai-docling`.

### Fix

The widget-comparison SLURM script was changed to use:

```text
/fs/vnas_Hssc/dsai/vib000/.conda/envs/canai-rag/bin/python
```

This avoided installing duplicate packages and kept the environments separated.

---

## Problem 5: Digital Docling form output was worse than scanned output

The digital form output contained the correct words but did not preserve the field relationships and checkbox states well.

### Fix

Digital interactive forms are now routed to PyMuPDF widget extraction.

Scanned forms continue to use Docling with OCR.

---

# Current Routing Logic

Based on the tests, the current simple routing logic is:

```text
PDF page
   ↓
Does PyMuPDF find interactive form widgets?
   ├── Yes
   │     ↓
   │  Extract fields directly with PyMuPDF
   │
   └── No
         ↓
      Is the page scanned or image-only?
         ├── Yes
         │     ↓
         │  Tesseract OCR + Docling
         │
         └── No
               ↓
            Standard Docling processing
```

For tables:

```text
Digital table
    → Docling without OCR

Scanned table
    → Tesseract OCR + Docling
```

For forms:

```text
Digital interactive form
    → PyMuPDF widgets

Scanned or flattened form
    → Tesseract OCR + Docling
```

---

# Simplified Final Results

```text
Digital table
    → Correct

Scanned table
    → 100% cell accuracy

Digital form with standard Docling
    → Text was found, but structure was weak

Digital form with PyMuPDF widgets
    → 100% field accuracy

Scanned form with Docling and Tesseract
    → 100% field accuracy
```

---

# Main Findings

The tests showed that no single method is best for every PDF type.

## Docling worked well for:

- Digital table detection
- Table reconstruction
- Scanned table processing
- Scanned form reading
- Preserving visual reading order after OCR

## PyMuPDF worked well for:

- Detecting digital interactive form widgets
- Extracting exact field names
- Extracting field values
- Reading checkbox states
- Providing structured form information directly

## Standard digital Docling parsing was weaker for:

- Connecting interactive form labels to their widget values
- Preserving checkbox states in digital forms
- Producing structured field-value relationships from interactive forms

---

# Important Limitation

All current results are from clean synthetic PDFs.

The current results show that the pipeline works under controlled conditions, but more realistic Government of Canada PDFs may contain:

- Low-resolution scans
- Skewed pages
- Faded text
- Complex tables
- Borderless tables
- Multi-page forms
- Handwritten fields
- Stamps and signatures
- French or bilingual content
- Flattened digital forms
- Charts mixed with tables and paragraphs

These cases still need to be evaluated before selecting a final extraction pipeline.

---

# Next Step

The next planned experiment is to test:

```text
04_digital_chart.pdf
04_scanned_chart.pdf
```

The goal will be to check whether Docling can:

- Detect the chart region
- Extract the chart title
- Read axis labels and legend text
- Preserve chart values
- Understand the relationship between labels and bars

A vision-language model such as Granite Vision or Qwen-VL may be needed for chart semantics because OCR alone can read labels and numbers without understanding how they connect visually.
