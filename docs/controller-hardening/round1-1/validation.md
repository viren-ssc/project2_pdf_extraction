# Round 1.1 validation

639/639 production tests, 146/146 focused tests, 26/26 Round 1 tests and 30/30 logical-counter tests passed: 841/841 executions, zero failures/errors/skips.

The retry-heavy fixture counts 60 logical completions from 240 terminal attempt records. With 100 created tasks over 180 seconds, measured Granite service is 10 logical tasks/minute/replica and raw CPU capacity is 6.12 lanes. Failure-then-success, duplicate rows, compaction/cleanup, restart, retry ancestry, migration and invalid-counter fallback are covered. The 815-sample historical replay has zero changed admission/allocation decisions relative to Round 1. It lacks retry-level counter evidence, so it cannot reconstruct historical logical service rates.

Schema 2 never relabels old attempt-counted totals; unreconstructable history remains INVALID. The existing synthetic recovery fixture was corrected from 60 created/600 final tasks to consistent 600/600 logical totals without changing its recovery assertions.

Full local evidence: `outputs/round1-1-logical-counter-20261102/` beside the repository. No commissioning run was launched; deferred Round 2 behavior remains unchanged.
