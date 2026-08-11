# Hybrid PyMuPDF–Tesseract Text Extraction

> Historical baseline: this experiment predates the active Docling-based
> `final-1.5` pipeline. It is retained for method comparison and should not be
> used as the production extraction entry point. Current production commands
> are documented in the repository root README.

This folder contains the hybrid PDF text-extraction workflow used for Project 2.

The Python script processes one PDF at a time:

```text
process_one_pdf.py
```

The PDF list used by the SLURM job array is stored beside the script:

```text
hybrid_pdf_list.txt
```

The SLURM script runs several PDFs in parallel:

```text
experiments/tesseract-hybrid/slurm/run_tesseract_array.sh
```

---

## Folder structure

```text
project2_pdf_extraction/
├── samples/
│   └── warc_pdf_samples/
│       └── all/
│           └── PDF files
├── experiments/
│   └── tesseract-hybrid/
│       ├── scripts/
│       │   ├── process_one_pdf.py
│       │   ├── hybrid_pdf_list.txt
│       │   └── README.md
│       └── slurm/
│           └── run_tesseract_array.sh
├── logs/
│   └── tesseract/
└── outputs/
    └── tesseract/
        └── slurm_runs/
```

The `all` folder contains the unique WARC PDF samples used for the complete experiment.

The category folders should not be combined for a full run because the same PDF may appear in several categories through symbolic links.

---

## How the hybrid method works

For each page, the script follows this process:

```text
Open the PDF page
        ↓
Extract the existing text with PyMuPDF
        ↓
Are at least 20 non-whitespace characters found?
        ├── Yes → Save the PyMuPDF text
        └── No  → Render the page as an image
                        ↓
                  Run Tesseract OCR
                        ↓
                  Save the OCR text
```

This approach uses:

- PyMuPDF for digital pages with a usable text layer
- Tesseract for scanned or image-only pages
- Page-by-page routing for PDFs that contain a mixture of page types

The default text threshold is 20 characters. It can be changed using:

```bash
--min-text-characters
```

---

## Output

Each PDF creates one output folder:

```text
experiments/tesseract-hybrid/outputs/run_<job-id>/
└── task_<task-id>_<pdf-name>/
    ├── <pdf-name>_extracted.txt
    └── summary.json
```

### Extracted text file

The `.txt` file contains the extracted text from every page.

Each page heading shows which method was used:

```text
--- Page 1 [pymupdf] ---

Text extracted from the embedded PDF text layer.


--- Page 2 [tesseract] ---

Text extracted using OCR.
```

### Compact JSON summary

The JSON file contains the main values needed to analyze the hybrid technique:

```json
{
  "pdf_name": "example.pdf",
  "status": "success",
  "total_pages": 20,
  "pages_processed": 20,
  "pages_successful": 20,
  "pages_failed": 0,
  "empty_pages": 0,
  "pymupdf_pages": 17,
  "tesseract_pages": 3,
  "ocr_avoidance_rate": 0.85,
  "characters_extracted": 28453,
  "runtime_seconds": 9.4215,
  "seconds_per_page": 0.4711,
  "pages_per_minute": 127.3684,
  "language": "eng+fra",
  "dpi": 300,
  "psm": 3,
  "min_text_characters": 20
}
```

The most useful fields are:

- `status`: whether the PDF completed successfully
- `pages_failed`: pages that could not be processed
- `empty_pages`: pages that finished but produced no text
- `pymupdf_pages`: pages handled using embedded text
- `tesseract_pages`: pages that required OCR
- `ocr_avoidance_rate`: proportion of pages that avoided OCR
- `characters_extracted`: amount of text returned
- `runtime_seconds`: total processing time
- `seconds_per_page`: average page-processing time
- `pages_per_minute`: processing speed

Error details are only added when a PDF or page fails.

---

## Requirements

The workflow uses the Conda environment:

```text
canai-rag
```

Load Conda and activate the environment:

```bash
source /fs/ssm/main/opt/anaconda/anaconda3_2023.09/anaconda_2023.09_all/x/etc/profile.d/conda.sh
conda activate canai-rag
```

Check Python, PyMuPDF, and Tesseract:

```bash
python --version
python -c "import fitz; print('PyMuPDF is available')"
tesseract --version
tesseract --list-langs
```

The Tesseract language list should include:

```text
eng
fra
```

---

## Process one PDF manually

Move to the project root:

```bash
cd ~/canai_projects/project2_pdf_extraction
```

Select the first WARC PDF:

```bash
PDF_PATH=$(find "$PWD/samples/warc_pdf_samples/all" \
  -maxdepth 1 \
  -type f \
  -iname "*.pdf" \
  | sort \
  | head -n 1)
```

Process the first two pages:

```bash
python experiments/tesseract-hybrid/scripts/process_one_pdf.py \
  --pdf "$PDF_PATH" \
  --output-root experiments/tesseract-hybrid/outputs/manual_test \
  --language eng+fra \
  --dpi 300 \
  --psm 3 \
  --max-pages 2 \
  --min-text-characters 20
```

To process every page, remove:

```bash
--max-pages 2
```

---

## Create the PDF list

The SLURM array reads PDF paths from:

```text
experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt
```

Generate the list from all unique WARC PDFs:

```bash
cd ~/canai_projects/project2_pdf_extraction

find "$PWD/samples/warc_pdf_samples/all" \
  -maxdepth 1 \
  -type f \
  -iname "*.pdf" \
  -print \
  | sort \
  > experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt
```

Check the number of PDFs:

```bash
wc -l \
  experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt
```

View the first few paths:

```bash
head -n 5 \
  experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt
```

Check that every listed PDF exists:

```bash
while IFS= read -r pdf; do
    if [[ ! -f "$pdf" ]]; then
        echo "Missing: $pdf"
    fi
done < experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt
```

Nothing should be printed when all paths are valid.

---

## Make the SLURM script executable

```bash
chmod +x experiments/tesseract-hybrid/slurm/run_tesseract_array.sh
```

The log directory must exist before submitting a job:

```bash
mkdir -p logs/tesseract
```

---


## Process all PDFs in parallel

This command calculates the correct array size using the number of paths in `hybrid_pdf_list.txt`:

```bash
cd ~/canai_projects/project2_pdf_extraction

mkdir -p logs/tesseract

PDF_LIST="experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt"

NUM_PDFS=$(wc -l < "$PDF_LIST")

if [[ "$NUM_PDFS" -eq 0 ]]; then
    echo "No PDFs were found. The job was not submitted."
else
    LAST_INDEX=$((NUM_PDFS - 1))

    echo "Submitting $NUM_PDFS PDFs"
    echo "Array range: 0-$LAST_INDEX"

    sbatch \
      --array=0-${LAST_INDEX}%5 \
      experiments/tesseract-hybrid/slurm/run_tesseract_array.sh \
      eng+fra \
      300
fi
```

The array setting means:

```text
0-${LAST_INDEX} → one SLURM task for each PDF
%5              → no more than five tasks run at once
```

There is no final page-limit argument, so every page of every PDF is processed.

---

## Monitor the job

After submission, SLURM prints a job ID:

```text
Submitted batch job 5615000
```

Check running or waiting tasks:

```bash
squeue -j 5615000
```

Check completed tasks:

```bash
sacct -j 5615000 \
  --format=JobID,JobName,State,ExitCode,Elapsed,Start,End,AllocCPUS,MaxRSS
```

A successful task normally shows:

```text
State: COMPLETED
ExitCode: 0:0
```

---

## Check the logs

Each task creates an output log and an error log:

```text
logs/tesseract/tesseract-hybrid-<job-id>_<task-id>.out
logs/tesseract/tesseract-hybrid-<job-id>_<task-id>.err
```

List all logs for a job:

```bash
ls -lh logs/tesseract/*5615000*
```

Read one output log:

```bash
cat logs/tesseract/tesseract-hybrid-5615000_0.out
```

Read one error log:

```bash
cat logs/tesseract/tesseract-hybrid-5615000_0.err
```

An empty `.err` file normally means that the task did not report an error.

---

## Check the results

Results are stored under:

```text
experiments/tesseract-hybrid/outputs/run_<job-id>/
```

List the output files:

```bash
find experiments/tesseract-hybrid/outputs/run_5615000 \
  -maxdepth 2 \
  -type f \
  | sort
```

Count completed summaries:

```bash
find experiments/tesseract-hybrid/outputs/run_5615000 \
  -name "summary.json" \
  | wc -l
```

Compare this with the number of PDFs:

```bash
wc -l \
  experiments/tesseract-hybrid/scripts/hybrid_pdf_list.txt
```

Format one JSON summary:

```bash
python -m json.tool \
  experiments/tesseract-hybrid/outputs/run_5615000/task_0_*/summary.json
```

---

## Current limitation

The current routing decision is based on the number of characters returned by PyMuPDF.

This works for many digital and scanned PDFs. However, a PDF can contain a bad or invisible text layer. PyMuPDF may return enough characters even when that text does not match the visible page.

The character threshold is therefore a useful first routing method, but suspicious text layers should be investigated in later experiments.

---

## Workflow summary

```text
Collect the unique WARC PDF paths
        ↓
Save the paths in hybrid_pdf_list.txt
        ↓
Submit a SLURM job array
        ↓
Assign one PDF to each array task
        ↓
Use PyMuPDF or Tesseract for every page
        ↓
Save one extracted-text file
        ↓
Save one compact JSON summary
        ↓
Inspect the logs and results
```
