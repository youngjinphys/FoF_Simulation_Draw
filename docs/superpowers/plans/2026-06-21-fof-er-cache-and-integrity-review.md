# FoF_ER Cache and Integrity Review Plan

**Goal:** Verify the recent scientific-code changes, prevent stale pair-count reuse, preserve result provenance, and remove only artifacts proven reproducible and obsolete.

- [x] Inspect catalog schema and trace selection, unit conversion, aggregation, and plotting paths directly.
- [x] Reproduce DD and RR stale-cache acceptance before implementation.
- [x] Add source/config/content validation and atomic writes for DD and RR caches.
- [x] Make one-realization sample scatter undefined rather than zero.
- [x] Encode 2pCF selection, random catalog, seed, estimator mode, and binning in outputs.
- [x] Reject mixed overlay bin/selection configurations instead of silently using the first config.
- [x] Fix HMF all-dataset x limits and remove unused HMF worker arguments.
- [x] Avoid duplicate spatial full-box products when one slice already spans the full box.
- [x] Remove the unused catalog-floor declaration and stale workflow claims.
- [x] Remove legacy `data/DD` caches and `.DS_Store`; preserve scientific outputs and validated caches.
- [x] Verify synthetic regressions, real E/R cached-vs-direct equality, bounded renders, static checks, and A-F dry-run integrity checks.
