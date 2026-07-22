from pathlib import Path
from urllib.parse import urlparse
import argparse
import re
import sys

from warcio.archiveiterator import ArchiveIterator

# Add the cloned repo's src folder so we can import its code
REPO_SRC = Path.home() / "canai_projects" / "ssc-dsai-data-curation" / "src"
sys.path.insert(0, str(REPO_SRC))

# Reuse the repo's WARC content-type detection logic
from curation.readers.warc import _detect_content_type


def safe_filename_from_url(url: str, index: int) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name

    if not name or not name.lower().endswith(".pdf"):
        name = f"extracted_from_warc_{index}.pdf"

    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("warc_path", help="Path to a .warc.gz file")
    parser.add_argument("--out-dir", default="extracted_pdfs")
    parser.add_argument("--limit", type=int, default=1)

    args = parser.parse_args()

    warc_path = Path(args.warc_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not warc_path.exists():
        print(f"ERROR: WARC file not found: {warc_path}")
        sys.exit(1)

    checked = 0
    extracted = 0

    with open(warc_path, "rb") as stream:
        for record in ArchiveIterator(stream):
            checked += 1

            if record.rec_type != "response":
                continue

            url = record.rec_headers.get_header("WARC-Target-URI") or ""

            # This is the raw payload bytes from the WARC record
            content_bytes = record.content_stream().read()

            # Reuse repo logic to classify the record
            content_type = _detect_content_type(record, content_bytes)

            if content_type == "pdf":
                extracted += 1

                filename = safe_filename_from_url(url, extracted)
                out_path = out_dir / filename

                with open(out_path, "wb") as f:
                    f.write(content_bytes)

                mime_type = record.rec_headers.get("WARC-Identified-Payload-Type", "unknown")

                print("PDF extracted")
                print(f"Saved to: {out_path}")
                print(f"URL: {url}")
                print(f"Detected content_type: {content_type}")
                print(f"MIME type: {mime_type}")
                print(f"First bytes: {content_bytes[:16]!r}")
                print()

                if extracted >= args.limit:
                    break

    print(f"Records checked: {checked}")
    print(f"PDFs extracted: {extracted}")


if __name__ == "__main__":
    main()