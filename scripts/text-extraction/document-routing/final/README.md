# PDF extraction modules

The production entry point is `warc_pipeline.py`; bounded resubmittable lanes
use `pipeline_refill.py`. See the repository [README](../../../../README.md),
[Slurm usage](../../../../slurm/README.md) and
[storage layout](../../../../docs/storage-layout.md) for operation.

`pipeline.py` handles one document's extraction. PyMuPDF inspection and Docling
layout/OCR/table/form processing route eligible page tasks to Chandra OCR 2
and picture crops to Granite Vision. `document_assembly.py` combines durable
outputs into CanonicalDocument and training text. Exact PDF and retained-image
identities, provenance, routing policy and quality rules are preserved across
CPU scheduling and unit compaction.

Tables retain canonical structured data and original CSV; VLM table correction
is not part of the production policy. Form handling is conservative. Content
retention and coverage are described in the existing
[policy](../../../../docs/pdf-content-retention-policy.md) and
[coverage documentation](../../../../docs/content-coverage.md).

CPU slots use persistent extractor children and request another admitted PDF
when free, including from later units. Units remain fixed membership and
publication containers. Model/commit/publication/retry use the same durable
claims and journals; the CPU candidate order never authorizes execution.

Run the permanent regression suite from this directory:

```bash
umask 0077
/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python -m unittest discover -p 'test_*.py'
```

Scale harnesses, forensic traces and generated acceptance reports belong in
external evidence roots, outside the production repository.
