# PWE Studio verification

Status: verified.

JUnit: 339 tests, 0 failures, 0 errors, 0 skipped.

|Mode|Device|Seconds|Cutoff|Gap (GHz)|M25 match and empirical guard|
|---|---|---:|---:|---:|---|
|forward|cuda|114.22|20|22.500006142|Not requested|
|inverse|cuda|585.94|25|22.509580425|True|

Numbers above are generated from saved run JSON, not transcribed from the UI.
The verifier checks checkpoint identities, payloads and derived spectral fields without running new physics.
Local run directories are excluded from Git by default; verification.json records IDs, source hashes and numerical checks.
This is application smoke verification, not additional continuum, full-zone, COMSOL or global-inverse validation.

The initial full test attempt encountered Windows path-length errors in temporary fixture directories.
Using a shorter disposable scratch path resolved them without changing scientific code or Windows security settings.
