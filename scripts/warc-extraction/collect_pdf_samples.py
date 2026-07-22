from pathlib import Path
from urllib.parse import urlparse
import argparse
import csv
import hashlib
import re
import sys

from warcio.archiveiterator import ArchiveIterator
import fitz  # PyMuPDF


def safe_filename(url: str, digest: str) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name

    if not name or not name.lower().endswith(".pdf"):
        name = f"warc_pdf_{digest}.pdf"

    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)

    if not name.lower().endswith(".pdf"):
        name += ".pdf"

    return f"{digest}_{name}"


def looks_like_pdf(record, content_bytes: bytes) -> bool:
    """
    Detect PDF using simple rules:
    1. raw bytes start with %PDF
    2. WARC MIME/header says PDF
    3. URL ends with .pdf
    """
    url = record.rec_headers.get_header("WARC-Target-URI") or ""
    mime_type = record.rec_headers.get("WARC-Identified-Payload-Type", "") or ""

    http_content_type = ""
    if record.http_headers:
        http_content_type = record.http_headers.get_header("Content-Type") or ""

    url_lower = url.lower()
    mime_lower = mime_type.lower()
    http_lower = http_content_type.lower()

    return (
        content_bytes.startswith(b"%PDF")
        or "pdf" in mime_lower
        or "pdf" in http_lower
        or url_lower.endswith(".pdf")
        or ".pdf?" in url_lower
    )


def detect_language_simple(text: str) -> str:
    """
    Lightweight language guess. Not perfect, but good enough for sample collection.
    """
    lower = text.lower()

    french_markers = [
        " le ", " la ", " les ", " des ", " une ", " pour ", " avec ",
        " renseignements ", " gouvernement ", " veuillez ", " français ",
        " québec ", " données ", " ministère ", " publique "
    ]

    english_markers = [
        " the ", " and ", " for ", " with ", " government ", " public ",
        " information ", " service ", " application ", " department ",
        " report ", " data "
    ]

    french_score = sum(marker in lower for marker in french_markers)
    english_score = sum(marker in lower for marker in english_markers)

    has_french_accents = any(ch in lower for ch in "éèêëàâùûôîïçœ")

    if french_score >= 2 and english_score >= 2:
        return "bilingual"

    if french_score > english_score or has_french_accents:
        return "french"

    if english_score > french_score:
        return "english"

    return "unknown"


def analyze_pdf(content_bytes: bytes) -> dict:
    """
    Analyze a PDF after extraction.
    """
    info = {
        "valid_pdf": False,
        "page_count": 0,
        "sample_text_chars": 0,
        "image_count": 0,
        "rotated_pages": 0,
        "language": "unknown",
        "labels": [],
        "error": "",
    }

    try:
        doc = fitz.open(stream=content_bytes, filetype="pdf")
    except Exception as e:
        info["error"] = f"Could not open PDF: {e}"
        return info

    info["valid_pdf"] = True
    info["page_count"] = doc.page_count

    sample_text_parts = []
    pages_to_check = min(doc.page_count, 5)

    for i in range(pages_to_check):
        page = doc[i]

        if page.rotation != 0:
            info["rotated_pages"] += 1

        try:
            text = page.get_text("text") or ""
        except Exception:
            text = ""

        sample_text_parts.append(text)

        try:
            info["image_count"] += len(page.get_images(full=True))
        except Exception:
            pass

    doc.close()

    sample_text = "\n".join(sample_text_parts)
    info["sample_text_chars"] = len(sample_text.strip())
    info["language"] = detect_language_simple(sample_text)

    page_count = info["page_count"]
    text_chars = info["sample_text_chars"]
    image_count = info["image_count"]
    rotated_pages = info["rotated_pages"]

    # Classification rules
    if text_chars >= 500:
        info["labels"].append("digital")
    elif image_count > 0 and text_chars < 100:
        info["labels"].append("scanned_or_image_only")

    if page_count >= 100:
        info["labels"].append("long_documents")

    if rotated_pages > 0:
        info["labels"].append("rotated")

    if info["language"] in {"english", "french", "bilingual"}:
        info["labels"].append(info["language"])

    lower_text = sample_text.lower()
    table_or_form_markers = [
        "form", "application", "signature", "date", "amount",
        "total", "table", "schedule", "invoice", "return",
        "nom", "signature", "montant", "date"
    ]

    if sum(marker in lower_text for marker in table_or_form_markers) >= 3:
        info["labels"].append("forms_or_tables")

    if not info["labels"]:
        info["labels"].append("unclassified")

    return info


def link_or_copy(src: Path, dst: Path):
    """
    Put a sample into a label folder.
    Try symlink first to avoid duplicating large PDF files.
    If symlink fails, copy the file.
    """
    if dst.exists():
        return

    try:
        dst.symlink_to(src.resolve())
    except Exception:
        import shutil
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("warc_path", help="Path to one .warc.gz file")
    parser.add_argument("--out-root", default="samples/warc_pdf_samples")
    parser.add_argument("--max-save", type=int, default=30)
    parser.add_argument("--max-pages", type=int, default=300)
    parser.add_argument("--max-mb", type=float, default=50.0)
    args = parser.parse_args()

    warc_path = Path(args.warc_path)
    out_root = Path(args.out_root)
    all_dir = out_root / "all"
    all_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = out_root / "pdf_sample_index.csv"

    if not warc_path.exists():
        print(f"ERROR: WARC file not found: {warc_path}")
        sys.exit(1)

    fieldnames = [
        "saved_path",
        "warc_path",
        "url",
        "http_content_type",
        "mime_type",
        "sha256",
        "size_mb",
        "page_count",
        "sample_text_chars",
        "image_count",
        "rotated_pages",
        "language",
        "labels",
        "error",
    ]

    records_checked = 0
    pdf_candidates = 0
    saved = 0

    with metadata_path.open("a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if metadata_path.stat().st_size == 0:
            writer.writeheader()

        with warc_path.open("rb") as stream:
            for record in ArchiveIterator(stream):
                records_checked += 1

                if record.rec_type != "response":
                    continue

                url = record.rec_headers.get_header("WARC-Target-URI") or ""
                mime_type = record.rec_headers.get("WARC-Identified-Payload-Type", "unknown") or "unknown"

                http_content_type = ""
                if record.http_headers:
                    http_content_type = record.http_headers.get_header("Content-Type") or ""

                content_bytes = record.content_stream().read()

                if not looks_like_pdf(record, content_bytes):
                    continue

                pdf_candidates += 1

                sha256 = hashlib.sha256(content_bytes).hexdigest()
                digest = sha256[:12]
                size_mb = len(content_bytes) / (1024 * 1024)

                if size_mb > args.max_mb:
                    print(f"Skipping large PDF: {size_mb:.1f} MB | {url}")
                    continue

                analysis = analyze_pdf(content_bytes)

                if not analysis["valid_pdf"]:
                    print(f"Skipping invalid PDF: {url}")
                    continue

                if analysis["page_count"] > args.max_pages:
                    print(f"Skipping {analysis['page_count']} page PDF | {url}")
                    continue

                filename = safe_filename(url, digest)
                saved_path = all_dir / filename

                if not saved_path.exists():
                    with saved_path.open("wb") as f:
                        f.write(content_bytes)

                for label in analysis["labels"]:
                    label_dir = out_root / label
                    label_dir.mkdir(parents=True, exist_ok=True)
                    link_or_copy(saved_path, label_dir / filename)

                writer.writerow({
                    "saved_path": str(saved_path),
                    "warc_path": str(warc_path),
                    "url": url,
                    "http_content_type": http_content_type,
                    "mime_type": mime_type,
                    "sha256": sha256,
                    "size_mb": f"{size_mb:.2f}",
                    "page_count": analysis["page_count"],
                    "sample_text_chars": analysis["sample_text_chars"],
                    "image_count": analysis["image_count"],
                    "rotated_pages": analysis["rotated_pages"],
                    "language": analysis["language"],
                    "labels": "|".join(analysis["labels"]),
                    "error": analysis["error"],
                })

                saved += 1

                print("=" * 80)
                print(f"Saved PDF #{saved}")
                print(f"Path: {saved_path}")
                print(f"URL: {url}")
                print(f"Pages: {analysis['page_count']}")
                print(f"Size: {size_mb:.2f} MB")
                print(f"Text chars first pages: {analysis['sample_text_chars']}")
                print(f"Images first pages: {analysis['image_count']}")
                print(f"Rotated pages first pages: {analysis['rotated_pages']}")
                print(f"Language: {analysis['language']}")
                print(f"Labels: {', '.join(analysis['labels'])}")

                if saved >= args.max_save:
                    break

    print()
    print("Done.")
    print(f"Records checked: {records_checked}")
    print(f"PDF candidates found: {pdf_candidates}")
    print(f"PDFs saved: {saved}")
    print(f"Metadata CSV: {metadata_path}")


if __name__ == "__main__":
    main()