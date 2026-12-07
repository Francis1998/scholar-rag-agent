# Migrations

The first release creates SQLite tables automatically for local-first usage. Future Alembic revisions should be added here when schema changes require explicit migration history.

## Additive independent-screening tables

Dual-reviewer screening adds `paper_screening_reviewer_decisions`,
`paper_screening_reviewer_history`, `paper_screening_resolutions` and
`paper_screening_protocols`, created with `CREATE TABLE IF NOT EXISTS` at startup.
Existing `paper_screening_decisions` and `paper_screening_history` rows are not
altered, copied or backfilled; they are read in place as the reserved reviewer
`default`. Rolling back to an earlier release leaves the new tables unused. See
[the dual-reviewer guide](../docs/guides/DUAL_REVIEWER_SCREENING_GUIDE.md#storage-and-migration).

## Additive data-extraction tables

Structured data extraction adds `data_extraction_forms`, `data_extraction_records`,
`data_extraction_consensus` and `data_extraction_events`, created with
`CREATE TABLE IF NOT EXISTS` at startup. No existing table is altered, copied or
backfilled; screening decisions and stored paper text are only read. Rolling back to an
earlier release leaves the new tables unused. See
[the data extraction guide](../docs/guides/DATA_EXTRACTION_GUIDE.md#storage-and-migration).
