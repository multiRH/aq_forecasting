---
name: data-check
description: Data-protection and security checklist when a change touches data loading, storage, logging, caches, external APIs or model calls - invariants enforced, no content in logs, tenant isolation, input validation, licences. Use whenever data flows change.
---

# Data check

Report each step as PASS or FAIL with evidence (file:line, test output).

## 1. Trace the data flow
- Follow the changed data from input (upload, sensor, API, dataset) to every sink: model, external service, storage, cache, log, export.
- Every path into a sensitive sink carries the project's **boundary type** (validated/redacted/licensed data), never a raw value.
  This project has no boundary type class. Its guards are functions: `aq_forecasting.data.prepare_data` (temporal split, train-only scalers, gap-free windows: INV-1) before training, and `aq_forecasting.forecast.latest_window` + `_check_representation` (complete, contiguous, latest window; same feature config: INV-4) before a forecast. Current data is cleaned with the bounds pinned in the checkpoint (`features_from_raw`). The only external service is optional MLflow (`helpers.Tracker`), which receives config, metrics and report files, never raw series.
- Data reused from storage, caches or model output is re-checked before it re-enters a sensitive step.

## 2. No bypass
- No new flag, environment variable or config option disables an invariant, in any mode.
- The guard still wraps every external model or service, including new providers and plugins.

## 3. Logs and audit
- Logs carry no content: no text, names, file names, images, crops, raw series of identifiable entities or coordinates of sensitive sites. Only event names, ids, counts and timings.
- The audit log records ids, versions, counts and status only.

## 4. Storage and tenants
This project: single user, no personal data, no tenants. Paths are resolved from `config["paths"]` only. Steps on encryption and tenant isolation are N/A (see the deviations in `docs/development/principles.md`); check instead that no data or artifacts are committed and that station data changes respect ADR 0003 (data outside the repository, licence, location granularity).
- Storage paths are resolved in one place; every storage call takes a tenant/user id.
- Sensitive data is encrypted at rest; deletion actually removes it (crypto-shredding where used).
- A test shows that tenant B cannot read tenant A's data.

## 5. Inputs, secrets, licences
- Inputs are validated before parsing: type by magic bytes, size, count and dimension limits; file names never used as paths.
- No secrets in code, config or git; secret scan passes.
- Licences of new dependencies, models, pretrained weights and datasets are recorded and compatible (imagery and weights often restrict use).

## 6. Tests and docs
- Release-blocking safety/privacy and security tests pass, including planted-value tests (a sensitive value seeded in the input appears in no prompt, store, file or log).
- New fixtures are synthetic only.
- Risk register, system/model card or DPIA updated if a data flow changed.
