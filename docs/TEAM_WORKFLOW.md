# Team workflow and ownership

The approved proposal names Laksh Panchal and Saketh. Roles below preserve that ownership while requiring shared review and integration.

| Workstream | Lead | Review / integration |
|---|---|---|
| Source selection, snapshot metadata, raw-data audit, cleaning rules | Laksh | Saketh reviews exclusions, target parsing, and snapshot reproducibility |
| Exploratory analysis, baseline/model comparison, neighborhood holdout | Saketh | Laksh reviews split integrity, leakage controls, and metric interpretation |
| ACS tract context, robustness and subgroup analysis | Shared; divide data/join and analysis tasks at kickoff | Both review geography joins and uncertainty |
| Report, visualizations, ethics/limitations, presentation | Shared | Each person reviews the other's sections and merges a single narrative |

## Collaboration routine

1. Keep raw files out of commits; commit source, config, source notes, and small derived tables only when useful.
2. Use short feature branches with descriptive names; open a pull request or perform a recorded peer review before merging.
3. For every cleaning or modeling decision, write the rationale in `docs/DECISION_LOG.md` (create it as decisions arise).
4. Assign one person to run the full pipeline from a clean environment before submission; the other independently checks the source citation, grouped split, and target/leakage policy.
5. In the final report, include a contribution table grounded in the Git history and review notes. Do not claim equal contributions unless the work log supports it.

## Initial responsibilities

- **Laksh:** obtain the dated NYC detailed listings snapshot, record URL/download metadata and checksum, run cleaning summary, verify target and extreme-price diagnostics.
- **Saketh:** inspect feature availability, validate that review/availability leakage fields are excluded, review median baselines and neighborhood group split.
- **Together:** review the first model output and decide which extension to tackle next (ACS tract context or second-snapshot comparison), documenting the decision and any changed scope.
