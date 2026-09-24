# Decisions

## Canonical table training text

Decision: Derive LLM-facing table text from CanonicalTable rather than HTML or
CSV.

Reason: Canonical cell structure preserves header-value relationships, spans,
and roles, while HTML is presentation markup.

Tradeoff: Legacy HTML and CSV temporarily remain during migration for
regression comparison.
