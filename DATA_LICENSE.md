# Data License and Redistribution Policy

This repository is designed for reproducible research code, not redistribution of licensed data.

The code, configuration, documentation, synthetic fixtures, table schemas, manifests, and non-proprietary derived metadata may be public. Raw and processed data obtained from WRDS, CRSP, Compustat, Capital IQ, DealScan, SDC, IBES, TAQ, or other licensed vendors must not be committed or redistributed.

Public releases should include:

- extraction SQL templates;
- schema maps and column inventories that do not reveal confidential credentials;
- manifests with row counts, date ranges, hashes, and configuration metadata;
- synthetic or toy fixtures for CI;
- generated figures and tables only when license terms allow publication.

Public releases must exclude:

- passwords, API keys, private keys, and `.pgpass`;
- raw WRDS/vendor extracts;
- processed firm-month panels derived from licensed raw data;
- private logs containing credentials or entitlement details.

Users must access licensed inputs through their own institutional subscriptions and rerun the pipeline in their own approved environment.
