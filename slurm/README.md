# Slurm launchers

All dataset logic lives in `warc_pipeline.py`; these scripts only request
resources, set environments, and invoke it. Every step is resumable: rerunning
a script continues unfinished work.

| Script | Purpose |
|---|---|
| `s1/run_s1_discover.sh` | Array over `INPUTS_FILE` lines `label<TAB>archive dir[<TAB>max archives]`: read-only discovery into `discovery/<label>/<dir>.jsonl` |
| `s1/run_s1_unit.sh` | Array over `UNITS_FILE` (one unit per line): `STAGES="cpu commit"` by default, `EXTRACT_WORKERS` Docling workers |
| `s1/run_s1_models.sh` | One A100 job: starts a vLLM server (`MODEL_KIND=chandra|granite`) on a job-unique port and processes every listed unit's batched tasks. `MODEL_ARGS=--retry-failed` re-runs failed tasks |
| `final/run_chandra_vllm.sh`, `final/run_granite_vllm.sh` | vLLM server launchers used by `run_s1_models.sh` |
| `download_docling_models.sh` | One-time Docling model download |

## Typical run

```bash
ROOT=/gpfs/fs7/ssc/ssc_dsai/.cache/project2-dataset/<run>
CLI=scripts/text-extraction/document-routing/final/warc_pipeline.py
PY=/gpfs/fs7/ssc/ssc_dsai/.cache/envs/vib000/canai-rag/bin/python

sbatch --clusters=gpsc5 --array=0-N --export=ALL,S1_ROOT=$ROOT,INPUTS_FILE=inputs.tsv slurm/s1/run_s1_discover.sh
$PY $CLI --root $ROOT plan --generation 1 --shards "discovery/*/*.jsonl" --unit-size 500
$PY $CLI --root $ROOT units --generation 1 > units.txt
sbatch --clusters=gpsc5 --array=0-M --export=ALL,S1_ROOT=$ROOT,UNITS_FILE=units.txt,STAGES=cpu slurm/s1/run_s1_unit.sh
sbatch --export=ALL,S1_ROOT=$ROOT,UNITS_FILE=units.txt,MODEL_KIND=chandra slurm/s1/run_s1_models.sh
sbatch --export=ALL,S1_ROOT=$ROOT,UNITS_FILE=units.txt,MODEL_KIND=granite slurm/s1/run_s1_models.sh
sbatch --clusters=gpsc5 --array=0-M --export=ALL,S1_ROOT=$ROOT,UNITS_FILE=units.txt,STAGES=commit slurm/s1/run_s1_unit.sh
$PY $CLI --root $ROOT publish            # add --flush for the final partial shard
$PY $CLI --root $ROOT status
```

Several model jobs may run at once; each unit's model lease is exclusive and
busy units are skipped. After a code fix, re-queue failures with
`retry --states extraction_failure|validation_failure [--reopen] --reason ...`.
Later generations are planned from new discovery shards with
`plan --generation 2 ...`; documents already seen are recorded as duplicates
and never re-extracted.

The source archives under `/gpfs/fs7/ssc/ssc_dsai/lac_warc_archive_*` are
read-only inputs. Never place a root inside them; the CLI refuses to.

Persistent [active-work admission](../docs/active-work-admission.md) applies to all
CLI stages. A Slurm array concurrency limit does not retire persistent resources.
Commissioning defaults permit 100 active document reservations across units,
with separately capped staging and a global entry/allocated-byte envelope.
`CAPACITY_WAIT_SECONDS` defaults to 5 (maximum 60); blocked CPU returns 3, but the
unit wrapper still runs a requested commit pass before returning that status.
Rerun selected arrays/CLI passes when downstream releases slots; no idle service
or automatic resubmission loop is added. A slow unit can retain unpublished staging,
so `publish --flush` may still be needed for small commissioning runs. See
[rolling admission](../docs/active-work-admission.md) for scope and recovery.

Q3D compacts safely reclaimable terminal units during `publish`, including after
each sealed shard. Maintenance is resumable and accepts mixed legacy/compact roots:

```bash
$PY $CLI --root $ROOT compact --limit 512
$PY $CLI --root $ROOT admission --set max_uncompacted_units=1000
$PY $CLI --root $ROOT status
$PY $CLI --root $ROOT retry --unit g0001-u00000 --document <sha256> \
  --states extraction_failure --reopen --reason "fixed extraction issue"
```

The high-water includes open work and unfinished reclamation. At capacity,
new units receive `control_state_high_water`; existing reservations can drain.
Publish or run maintenance, then rerun the blocked work. Compaction failures
remain visible and consume capacity until recovered. Historical retry selects
a new one-document item using compact provenance; it does not restore the old
unit directory. No new OCR/model execution is part of compaction.

New generation plans keep all future unit membership in a generation gzip pack
and SQLite locator index. `units` streams logical IDs for the existing Slurm
selectors. `cpu --unit ID` materializes only that selected unit after Q3B/Q3D
admission; `cpu` without a selector admits units incrementally. Exit 3 means
capacity stopped admission. Drain models/commit/publication and rerun the same
selectors. `models`, `commit`, and `publish` inspect only materialized work.
Do not enumerate future work with `ls units`: that directory is now the physical
processing window. Old eager generation manifests remain supported. See the
[lazy planning review](../docs/q3d-lazy-unit-materialization.md).
