# Project 2 storage layout

## Decision

Large PDF inputs, extraction outputs, and scale-experiment state must not be
stored below the repository in HOME. The SSC cluster defaults are:

```text
/gpfs/fs7/ssc/ssc_dsai/.cache/project2-warc-pdfs-20k/pdfs
/gpfs/fs7/ssc/ssc_dsai/.cache/project2-final-outputs
/gpfs/fs7/ssc/ssc_dsai/.cache/project2-scale-manifests
```

The source repository and small log files remain under HOME. Existing local
symlinks may point to the GPFS data, but production scripts must not depend on
those symlinks.

## Output grouping

Every scale submission gets a group named from `RUN_PREFIX` by default. Each
document extraction is stored below that group:

```text
project2-final-outputs/
  cascade_1000_20260903_120000/
    cascade_1000_20260903_120000_000001_<document-id>/
    cascade_1000_20260903_120000_000002_<document-id>/
```

This keeps one experiment removable, measurable, and inspectable as a unit.
The group must not already exist when a new scale experiment is submitted.
This prevents accidental mixing or overwriting of separate experiments.

Single-document submissions continue to use one folder named by `RUN_NAME`
directly below the output root. That folder is already the complete run.
The submitter explicitly clears any inherited `RUN_GROUP` so environment from
a prior scale submission cannot redirect one stage of a single-document run.

## Configuration contract

The shell entry points accept these environment variables:

- `PROJECT2_STORAGE_ROOT`: common cluster storage root.
- `PROJECT2_PDF_ROOT`: directory containing input PDFs.
- `PROJECT2_OUTPUT_ROOT`: trusted root for extracted document runs.
- `PROJECT2_STATE_ROOT`: root for durable scale manifests and queues.
- `RUN_GROUP`: optional scale output group; defaults to `RUN_PREFIX`.

`PDF_ROOT` remains an accepted scale-submission override for compatibility.
Explicit values take precedence over the SSC defaults, allowing fixtures and
other approved filesystems to be used without editing scripts.

## Operational consequences

The output and state roots must be visible from every participating cluster.
Job-local temporary files should use `SLURM_TMPDIR` when it is available.
Model caches remain separate from document inputs and outputs. Moving GPFS
directories after an experiment begins is unsupported because durable queue
records contain absolute paths.
