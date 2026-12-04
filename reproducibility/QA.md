# Release QA · December 3, 2026

**Private faculty review scope.** 131 tracked files. 93 exact source copies, 9 documented release adaptations and 29 release-created files. The [release manifest](../RELEASE_MANIFEST.csv) covers every file except itself. The [source map](../SOURCE_TO_RELEASE_MAP.csv) records original and release identities and grouped exclusions. The full path-level ledger stays with the custodian because excluded names can disclose private information.

| Category | Files |
|---|---:|
| Configuration | 11 |
| Documentation | 19 |
| Environment | 3 |
| Figure | 18 |
| Frozen result table | 13 |
| Provenance and QC | 18 |
| Repository metadata | 3 |
| Source | 45 |
| Test | 1 |

Figures comprise nine plots in two formats. The test module contains 11 release tests. Frozen table counts include secondary and presentation tables. QC and freeze manifests are counted separately. Of 35,289 original regular files, 35,187 were omitted. Twelve symbolic links were also excluded. Two read-only inventories agreed on paths, sizes, modification times and SHA-256 of all regular files.

## Checks

Ten release check groups passed, zero failed in the final run. These groups cover packaging and saved evidence. See [scientific limits](known_limitations.md) for untested pathways.

| Group | Evidence |
|---|---|
| Source preservation | Two matching inventories. No edits to the authoritative tree. |
| Historical controls | All 26 Phase 5 path comparisons matched. V2 downstream copies agree. |
| Predictions and folds | Complete keys, recorded outer holdouts and inner pair coverage. Participant scores reconcile. |
| Reporting | All primary performance and contrast rows match upstream summaries. Mean differences and Holm decisions reconcile. |
| Figures | All distributed PNG and PDF files matched freeze hashes, decoded or rendered and were visually inspected. |
| Framework | 11 tests and synthetic example pass. Read-only archive adapter preserved tokens for 1,392 restricted bundles. Original assessment suite excluded. |
| Code and metadata | Python compilation, runtime imports for the framework, JSON parsing and citation YAML parsing. Scientific imports checked statically because historical packages were not installed. |
| Navigation | Local Markdown targets resolve. Historical paths and omitted source dependencies are documented. |
| Privacy and size | Reviewed staged paths, textual patterns, pseudonymous study codes, plot metadata and sizes. No detected credential or protected assessment payload. No general redistribution license. |
| Git and integrity | Independent main, sole DSRM origin, empty private upstream at intake. Staged bytes checked against source mapping and release hashes. |

The original Windows account label in frozen provenance is a generic workstation path. Only public study codes needed for method provenance remain. Review these again before public release. Automated scans cannot prove absence of sensitive information. File counts and checksums cannot establish scientific validity.
