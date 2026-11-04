# Deferred to Round 2+

- Long-PDF and progress-aware productivity; this round retains the existing productive-progress horizon and does not add timeouts or hard-PDF routing.
- Potentially retained Docling/converter memory; no leak is asserted from charged-memory totals.
- Publication head-of-line blocking and segment-level architecture.
- Newly added GPU consumer-readiness behavior.
- Secondary cpu_admission_limit/model-pressure authority cleanup.
- Slow reconciliation dependency and cost of authoritative journal scans. Compact telemetry adds bounded per-unit totals on this existing slow path; no new fast-loop scan is introduced.
- GPU-pressure/GPU-scale feedback and elasticity tuning.
- Document failure taxonomy and image-size failure handling.

OCR routing, Docling/Tesseract behavior, model semantics/weights, endpoint concurrency eight, vLLM configuration, memory thresholds/hysteresis, startup telemetry lifecycle, publication/Parquet/TAR semantics, resource accounting and protected archives were not changed. The only compaction addition preserves telemetry totals before journal deletion; authoritative seals, cleanup/publication formats and decisions are unchanged.
