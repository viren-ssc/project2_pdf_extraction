# Original 10K commissioning record — 2026-11-04

This directory preserves the reviewed release, launch implementation and operational gate decisions. These are archival copies; the operational files remain under the original workspace `outputs/` directories. No running job, frozen source file, controller, cohort, retry history or publication was changed to create this record.

## Accepted release

`accepted-release/accepted-source.tar.gz` contains exactly the 114 files in the accepted freeze for `r31-estale-final-931411607d70aa7e`. File contents match every frozen SHA-256. The accepted release has 1019/1019 recorded acceptance passes. This snapshot is distinct from the repository working-tree implementation; the accepted snapshot was developed and frozen separately. Committing that working tree does not assert it is byte-identical to the accepted release.

## Launch integration

`launch-integration/` preserves the continuation adapter (30/30 recorded tests) and final Slurm integration (27/27 recorded tests), their configurations, passing test evidence and operator procedures. Python copies use `.py.txt` to keep archived tests out of normal repository test discovery. Their bytes are unchanged. `provenance.json` maps every archive file to its operational path and SHA-256.

Configurations, validation manifests and certificates deliberately retain absolute original workspace paths. They are historical, environment-bound evidence, not portable installation configuration. The reviewed executable remains `outputs/10k-launch-integration-20261104/launch.py` in that workspace. Do not treat an archival copy as another active deployment. Original baseline inspection describes the original 10,000 identities and four preserved publications.

The launcher uses immutable shell paths through Slurm `--wrap`, records durable submission intent, forbids blind retries after uncertain acknowledgement, and reuses recovery ownership leases. It must pass authentic clearance and quiescence before provisioning six Chandra and two Granite services. Commit creation grants no additional launch clearance.

## Operational evidence

At the 19:14 UTC scheduler snapshot, cluster-specific queue and accounting access had recovered. Both long workers were RUNNING; recovery supervisor gpsc5/6370516 had FAILED at 19:03:58 UTC during the scheduler outage. No replacement supervisor or additional GPU fleet was started.

The 1717-page natural completion was cleared using accepted publication/coverage/provenance validators plus present-day terminal accounting, no claims and a free original controller ownership lease. Its historical overall cleanup result remains explicitly inconclusive. The reviewed certificate is SHA-256-bound into the original release gates, whose aggregate `long_recovery_passed` remains false.

The 1745/1753 terminal clearance and recovery quiescence remain unresolved. Original 10K submission: NO. Newly published 10K documents: 0. The approved retained-exhaustion disposition preserves the content-limit and launcher-failure histories and grants no fourth allocation.

Bulk corpus data, live admission/controller/claim snapshots, model caches, mutable submission records and worker logs are excluded. References to external evidence remain references; the archive does not claim to contain every referenced runtime artifact.
