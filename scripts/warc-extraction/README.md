# WARC PDF Extraction Summary

> Project boundary: these scripts support targeted sample collection and
> extraction experiments in Project 2. Corpus-wide WARC cataloguing,
> deduplication, and shared curation belong to Project 1. Do not overwrite
> shared curation outputs with these scripts.

This README records the sample-collection work that produced the curated PDFs
under `samples/warc_pdf_samples/`. The active WARC pilot additionally validates
payload signatures with
`scripts/text-extraction/document-routing/final/validate_pdf_manifest.py`
before submitting PDF jobs. A `.pdf` filename or HTTP MIME type alone is not
sufficient evidence that a payload is a PDF.

For this part of the project, the goal was to extract real PDF samples from the WARC archive data. The WARC files are stored on the shared SSC filesystem, under paths like:

```bash
/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_10408
/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_7084
/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_3935
```

At first, I wanted sample PDFs from the WARC data, but the challenge was to extract the PDFs myself directly from the WARC records. The important idea is that each WARC record stores the original web resource in raw byte format. So if a WARC record contains a PDF, then the content of that record is already the raw PDF bytes. That means we can take those bytes and save them directly as a `.pdf` file.

To do this, I created a `warc-extraction` folder inside my Project 2 workspace:

```bash
~/canai_projects/project2_pdf_extraction/scripts/warc-extraction
```

This folder currently contains two scripts:

```bash
collect_pdf_samples.py
pdf_extractor.py
```

## 1. `pdf_extractor.py`

The first script, `pdf_extractor.py`, was used to test the basic idea of extracting one PDF from a WARC file.

The script opens a `.warc.gz` file, loops through the WARC records, checks which records are HTTP response records, and then checks whether the record looks like a PDF. If it finds a PDF record, it saves the raw content bytes into a `.pdf` file.

The basic flow is:

```text
Open WARC file
    ↓
Loop through WARC records
    ↓
Find response records
    ↓
Check if the content is a PDF
    ↓
Save the raw bytes as a .pdf file
```

I also reused the detection idea from the `ssc-dsai-data-curation` GitHub repo. That repo has WARC reader code that detects content type using things like MIME type, URL extension, and raw byte detection. This helped confirm that checking for PDF records this way is the correct approach.

To run the script, use:

```bash
cd ~/canai_projects/project2_pdf_extraction

python scripts/warc-extraction/pdf_extractor.py \
/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_10408/dir_0104/ARCHIVEIT-10408-EXTERNAL-20201223000000-GOC--MISC-CRAWLS-20120111070447-00020-v41webarcc01.warc.gz
```

This worked, and I was able to extract one real PDF from the WARC data. The first PDF happened to be very large, around 2000+ pages, which showed that the extraction worked but also showed that we needed a better way to collect smaller and more useful PDF samples.

## 2. `collect_pdf_samples.py`

After confirming that one PDF could be extracted, I created a second script called `collect_pdf_samples.py`.

This script is more useful because it collects many PDF samples and organizes them into categories. Instead of stopping after the first PDF, it scans through WARC files, extracts PDF candidates, analyzes them with PyMuPDF, and saves them into folders based on their type.

The script can classify PDFs into categories such as:

```text
digital
scanned_or_image_only
english
french
bilingual
rotated
long_documents
forms_or_tables
```

PLEASE NOTE: The pdf classification is not 100% accurate

The idea is:

```text
Extract PDF bytes from WARC
    ↓
Open the PDF with PyMuPDF
    ↓
Check page count, text amount, image count, rotation, and language clues
    ↓
Assign labels
    ↓
Save the PDF into matching folders
```

For example, if PyMuPDF finds very little text but the PDF has images, the script labels it as:

```text
scanned_or_image_only
```

If the PDF has rotated pages, it gets added to:

```text
rotated
```

If the extracted text contains French or English language clues, it can be added to:

```text
french
english
bilingual
```

To run it on one WARC file:

```bash
cd ~/canai_projects/project2_pdf_extraction

python scripts/warc-extraction/collect_pdf_samples.py \
/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_10408/dir_0104/ARCHIVEIT-10408-EXTERNAL-20201223000000-GOC--MISC-CRAWLS-20120111070447-00020-v41webarcc01.warc.gz \
--max-save 20 \
--max-pages 300 \
--max-mb 50
```

The options mean:

```text
--max-save 20     Save up to 20 PDFs from that WARC file
--max-pages 300   Skip PDFs with more than 300 pages
--max-mb 50       Skip PDFs larger than 50 MB
```

The output is saved under:

```bash
samples/warc_pdf_samples
```

Inside that folder, the script creates category folders. For example:

```bash
samples/warc_pdf_samples/all
samples/warc_pdf_samples/scanned_or_image_only
samples/warc_pdf_samples/rotated
samples/warc_pdf_samples/digital
samples/warc_pdf_samples/english
samples/warc_pdf_samples/french
samples/warc_pdf_samples/bilingual
```

The `all` folder stores the main extracted PDFs, and the category folders organize the useful examples.

## 3. Scanning multiple WARC files

After testing with one WARC file, I scanned multiple WARC files to collect more variety. This was important because one WARC file may only contain one type of PDF. For example, the first WARC file gave mostly scanned political return PDFs.

To scan multiple WARC files, I created a list of WARC files from the three archive folders:

```bash
cd ~/canai_projects/project2_pdf_extraction

mkdir -p samples/warc_pdf_samples

find /gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_10408 \
     /gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_7084 \
     /gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_3935 \
     -name "*.warc.gz" | head -n 30 > samples/warc_pdf_samples/warc_file_list.txt
```

Then I looped through that list:

```bash
while read warc; do
  echo "============================================================"
  echo "Scanning $warc"
  python scripts/warc-extraction/collect_pdf_samples.py "$warc" \
    --max-save 10 \
    --max-pages 300 \
    --max-mb 50
done < samples/warc_pdf_samples/warc_file_list.txt
```

This successfully extracted around 700 PDFs. That showed the script was working well, but it also created too many files and used too much storage.

## 4. Reducing the sample set

Since 700 PDFs were too many, I reduced the collection so that each category folder kept only 5 PDFs. The goal was to keep a small benchmark set instead of storing every extracted PDF.

The final idea was:

```text
Keep 5 scanned PDFs
Keep 5 rotated PDFs
Keep 5 digital PDFs
Keep 5 English PDFs
Keep 5 French PDFs
Keep 5 bilingual PDFs
etc.
```

The `all` folder should only keep the PDFs that are still used by the category folders. This way, we do not waste space storing hundreds of unused PDFs.

After cleanup, the sample folder became much smaller and easier to work with.

## 5. Final result

At the end, the `warc-extraction` folder can be used for two things:

```text
pdf_extractor.py
    Simple script for proving that one PDF can be extracted from a WARC record.

collect_pdf_samples.py
    Bigger script for scanning WARC files, extracting many PDFs, analyzing them, and sorting them into useful categories.
```

This gives us a small real-world PDF sample set from the WARC data. These samples can now be used to test PDF extraction tools like PyMuPDF, OCR tools, and future cleaning pipelines.

The important concept is that WARC files do not need to be converted into PDFs. The PDF already exists inside the WARC record as raw bytes. We just need to find records that are actually PDFs and save their content bytes as `.pdf` files.

## 6. Balanced 20,000-PDF concurrency corpus

The large concurrency corpus is collected separately from the curated samples:

```bash
bash slurm/warc-extraction/submit_balanced_pdf_collection.sh
```

The collector targets 6,667 unique PDFs from archives 10408 and 7084 and
6,666 from archive 3935. It limits the number accepted from each WARC file so
the corpus covers many source files. PDFs are deduplicated globally by full
SHA-256 and stored under `local-data/warc-pdfs-20k/pdfs/`. The append-only JSONL
manifest preserves the source WARC path, WARC record ID, URL, MIME headers,
payload size, observable page count, and hash. The page count is `null` when
page objects are stored in compressed object streams.

All source WARC files are opened with read-only mode. The collection scripts do
not create, edit, move, or delete anything under the three archive roots. A
rerun resumes from the existing manifest and never overwrites an extracted PDF.
The collector rejects output paths that overlap an archive root, holds an
exclusive collection lock, verifies saved hashes during resume, and limits one
payload to 512 MiB by default. The WARC order is deterministically shuffled for
broader coverage across archive names and crawl periods. Corpus files and full
provenance manifests use owner-only permissions because source URLs can contain
sensitive query parameters.

The 512 MiB payload limit is also a non-overridable ceiling. The collector uses
bounded byte-level checks for the PDF header, EOF marker, startxref target,
encryption marker, and observable page count. It does not invoke a native PDF
parser on WARC-derived bytes. Exact page counts for compressed object streams
are deferred to the one-PDF extraction job. One WARC file also has fixed record
and hard elapsed-time budgets, and archive enumeration has a fixed file-count
ceiling. Malformed, encrypted, and over-limit documents are rejected without
being added to the corpus. The collector creates corpus
directories as mode `0700` and files as mode `0600`, rejects symlinked state
paths, and uses exclusive or no-follow file creation for persistent state.
