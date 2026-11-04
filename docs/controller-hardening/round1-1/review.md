# Round 1.1 narrow review

Reviewed compact-counter creation, SQLite identity/schema handling, runtime aggregation, estimator deltas, explicit invalidation and all uses of created/finals/service rates. Search output is in unit-review-search.txt. The unit map and authority audit distinguish logical tasks, current result rows, terminal attempt records, worker/HTTP attempts, documents, lane time and replica time.

No second current-result resolver was added. The cumulative ever-terminal set deliberately differs from production's last-row current-result gauge. Tests invoke `_model_results` directly to prove that distinction, including later success, latest nonfinal reopen and append-order replay. Source-generation/claim changes never create new completions for the same canonical logical identity. Compact retry ancestry resolves to the original unit, including after restart/marker cleanup.

A per-key terminal bit is needed for exact monotonic union across reopened or partial history copies; max of per-unit cardinalities alone would lose identities when different keys become terminal in different copies. Schema migration never keeps old attempt-counted totals alongside the new logical bits. Missing historical compacted keys cause explicit INVALID telemetry and fallback, rather than fabricated reconstruction.

Validation checks cumulative endpoints, not the false requirement that completion deltas must be below creation deltas in each interval. It also invalidates a corrupt observation reusing a formerly valid timestamp, so an old qualified service cap cannot survive just because the counter endpoint timestamp did not advance. The only runtime change propagates counter validity/diagnostics/schema metadata through existing root aggregation. No rate, TTL, admission, scale, memory, retirement or scheduler policy is tuned.

The pre-existing Round 1 recovery test had supplied 600 finals for 60 created tasks per interval. Its synthetic created count was corrected to 600, while preserving all recovery/liveness assertions. This is the only change to an existing test. All original production, focused and Round 1 checks are run separately from the new Round 1.1 cases.

The compaction/publication implementation, model semantics, authority resolvers, retry execution, resource accounting, memory/lifecycle implementation, vLLM settings and deferred Round 2 areas are unchanged. Round 1.1 production changes are confined to capacity_observations.py, validity propagation in elastic_runtime.py, and defensive endpoint validation/diagnostics in elastic_capacity.py.
