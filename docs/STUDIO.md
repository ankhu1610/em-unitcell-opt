# PWE Studio: local forward and inverse modeling

PWE Studio is a local browser interface to the maintained scientific workflow.
It is not a hosted website, a trained model, or a replacement solver. The
interface uses ordinary HTML, CSS, SVG and canvas; the server uses Python's
standard library. No Node build, JavaScript download, cloud account, scikit-learn
or additional runtime dependency is required.

![PWE Studio presentation view with a fresh M25-checked inverse result](../results/studio_verification_v1/studio-preview.jpg)

## Launch

On this Windows checkout, double-click **start_pwe_studio.cmd** in the repository
root. It opens your default browser at `http://127.0.0.1:8765` and keeps a console
open for the local server. Keep that console running while using Studio.
Close the server with **Ctrl+C**; active computation stops at its next safe
checkpoint, not necessarily immediately during a matrix solve.

The launcher chooses, in order:

1. An explicitly configured `PWE_PYTHON` executable, if provided.
2. The repository's `.venv/Scripts/python.exe`.
3. The existing sibling `.venvs/pwe-only-review/Scripts/python.exe` on this laptop.
4. `python` on PATH.

For any supported platform, from a configured physics environment:

```powershell
python scripts/launch_studio.py
```

Alternative port, or manual browser opening:

```powershell
python scripts/launch_studio.py --port 8766 --no-browser
```

Use the printed **127.0.0.1** URL. The server deliberately rejects other Host
names and binds only to loopback. Do not expose it through a public tunnel or
bind it to a network interface. There is no remote authentication system.

Installation is the same as the physics package in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
The repository's `configs/` and saved `results/` must remain available beside
the launcher. The UI is currently a source-checkout application; an installed
wheel alone does not include the research evidence needed to run it.

## A short demonstration for your guide

1. Open Studio. It loads the saved 22.5 GHz target example, with its genuine
   M25 spectrum and L1/L2 geometry. No simulation starts on page load.
2. Explain the two air inclusions and the dielectric background using the
   **Unit cell** diagram and **Methods & materials** section.
3. Point to the two bands, shaded positive-gap interval, edge frequencies,
   center frequency and relative gap. Hover over the bands, or focus the
   diagram and use the left/right arrow keys, to inspect individual samples.
4. Choose the other saved target examples to show different checked designs
   instantly. The displayed target error belongs to the displayed result's
   target, not an unsubmitted input in the inverse form.
5. Use **Presentation view** to hide the control column and enlarge the plots.
   This changes layout only; it does not alter settings or start calculations.
6. Show the response map. Its contours propose geometries, but are not verified
   spectra. Clicking it changes L1/L2 and selects a manual inverse start.
7. Export the cell or bands as SVG for a report. Export the result JSON to
   retain full precision, spectra, numerical checks and the inverse trace.

Changing L1/L2 updates the unit-cell drawing immediately. A prominent warning
states that the old spectrum and metrics still belong to the previous geometry.
The spectrum does **not** change until a real forward calculation completes or
another saved example is loaded. The band SVG includes its evaluated L1/L2 in
its title/description; the cell SVG represents the current input geometry.

## Forward mode

Set the parent-triangle side lengths within the physical bounds derived from
`configs/pure_pwe_math_inverse_v1.json`. Select CPU or CUDA under **Solver &
runtime settings**, choose a runtime budget, acknowledge the exploratory scope,
then press **Run forward model**.

The server evaluates the full 281-point path with the unchanged
`QuadratureForward` evaluator at M20. It uses the fixed radial-projector
quadrature, material Fourier matrices, CPU/device checks, residual checks and
analytic edge sensitivities already implemented in the repository. A forward
result is explicitly labeled **M20 only**: it is not silently promoted to an
M25-validated result.

## Inverse mode

Choose a positive target gap and one of two starts:

- **Atlas-guided proposal:** deterministically choose the nearest target
  response on an 81 × 81 RBF proposal grid built from the saved PWE observations.
- **Current L1/L2 geometry:** start directly from the input geometry.

The proposal grid reuses the existing thin-plate RBF implementation and
smoothing 0.02. It does not train an ML model and does not use COMSOL spectra.
Unlike the historical four-target batch, interactive requests do not enforce
separation from previously checked candidates: they are individual requests,
not an attempt to establish four new, spatially separated validations.

The bounded trust-region algorithm performs fresh M20 evaluations, with
analytic gradients where reliable and coordinate polling otherwise. All
existing trust-region controls are retained, including at most 12 trial
evaluations plus the initial evaluation. The final candidate is evaluated at
M25 **without changing its geometry**, even if the M20 search did not match.

Success requires the local search to match and both independent checks to pass:

- `abs(G25 - target) <= 0.05 GHz`;
- `abs(G20 - target) + abs(G25 - G20) <= 0.05 GHz`.

The internal M20 search tolerance remains 0.01 GHz. An unresolved result remains
visible with its failed checks; it does not imply that a target is impossible.

## Materials, geometry and plotting conventions

The UI implements the supported **para** family only. The frozen authority is
`configs/geometry_spec.yaml`; the unresolved `r1` provenance is not exposed as
an interchangeable material/model choice.

- Hexagonal primitive vectors: `(a, 0)` and `(a/2, sqrt(3)*a/2)`.
- Lattice constant: `a = 242.5 micrometres`.
- Dielectric background: relative permittivity 9, refractive index 3.
- Air holes: relative permittivity 1, refractive index 1.
- Each inclusion: intersection of a parent equilateral triangle with a
  concentric disk of radius `L / (1.5*sqrt(3))`.
- Ideal evaluator centers: downward L1 at `(a, a/sqrt(3))`, upward L2 at
  `(a/2, a/(2*sqrt(3)))`. The displayed primitive cell includes periodic copies
  clipped to its boundary. The drawing uses ideal evaluator coordinates,
  not the rounded decimal annotations in the COMSOL specification.
- Lossless, nondispersive dielectric model: do not label this an experimentally
  characterized material or identify its composition without separate evidence.
- TE/H_z convention: magnetic field out of plane, electric field in plane;
  equivalent to the saved COMSOL 2D TM naming convention.
- The spectrum covers `t = 0.10...2.90`, step 0.01, on Gamma–M–K–Gamma.
  Gamma endpoints are excluded. The plot does not fabricate endpoint values.
- `gap = min(f2) - max(f1)`, signed. Negative gaps mean overlap and are not
  shaded as positive gaps. Frequencies are displayed in GHz.

The map is a proposal visualization, not a full-zone or continuum certificate.
Neither inverse mode nor the map performs unrestricted topology optimization,
establishes uniqueness, or proves fabrication tolerance. Material properties,
lattice and numerical acceptance thresholds are intentionally read-only.

## Progress, cancellation and evidence

One physics job runs at a time per Studio server. A second request is rejected
while a job is active. The progress indicator counts completed k points in the
**current spectrum**, not the whole inverse search. Matrix assembly, active-edge
checks and derivative work are additional phases. No artificial ETA is shown.
Reloading the browser reconnects to the active job while the server is alive.

The runtime budget is a cooperative stop limit (1–120 minutes), checked between
numerical stages and path points. A long uninterruptible eigensolve may finish
after the requested deadline. **Cancel** also waits for the next safe boundary.
The job is not marked successful if cancelled, timed out, or failed.

Each request creates a separate UUID directory under `results/studio_runs/`:

```text
request.json       Exact input and exploratory acknowledgement
manifest.json      Scientific config, evidence checks, source hashes and seed
evaluations/       Integrity-checked, full-precision evaluator checkpoints
result.json        Completed spectrum; inverse assessment and trace if applicable
status.json        Terminal status, elapsed time and evaluation log
failure.json       Error and local traceback, only when failed
```

Numerical and full-path angular readiness guards run before live evaluation.
The manifest records current Python implementation hashes and the atlas source
hash. Historical result directories are never output targets. Session evidence
is ignored by Git by default; deliberately archive chosen runs if needed.
Browser job history is in-memory; restarting the server does not automatically
resume an interrupted job. Its existing checkpoints remain on disk.

## Security and testing

Only three frontend assets and specific JSON API routes are served. There is
no directory browsing, arbitrary-file route, upload, shell-command API or
external CDN. Writes require a per-server session token; Host/Origin checks
reject cross-origin access. Numerical inputs are finite and bounded. Security
headers prevent framing and restrict scripts/connections to the local origin.

`tests/test_studio.py` checks the real saved catalog, signed-gap metrics,
request validation, transport security, single-worker behavior, cancellation,
timeouts, failed gates and unchanged-candidate refinement. Its injected linear
evaluator is a **test fixture only** and is never an application/demo mode.
The production UI has no fake solver or synthetic fallback.

Run the entire maintained suite as usual:

```powershell
python -m pytest tests/ -v
```

If a sandbox cannot access the existing OS pytest temporary directory, use a
new, disposable directory inside `scratch/` with `--basetemp`, and disable the
optional cache with `-p no:cacheprovider`. Never point `--basetemp` at a directory
containing research data; pytest manages and may clear that temporary directory.

## Verification record

The implementation was exercised through the browser with actual GPU forward
and atlas-guided inverse requests, not just the injected unit-test evaluator.
See the [generated verification report](../results/studio_verification_v1/VERIFICATION.md)
for measured runtimes, final gap values and suite results, and its adjacent
`verification.json` for source hashes and numerical checks. These timings are
observations for those requests on this laptop, not guarantees for other targets.

To recheck those local run checkpoints without launching physics:

```powershell
python scripts/verify_studio_runs.py <forward-job-id> <inverse-job-id> --save
```

Browser checks covered mode switching, saved examples, dimension edits and the
stale-spectrum warning, keyboard band inspection, SVG download, reattachment to
an active inverse job after reload, presentation mode, and desktop/mobile layout
widths. The screenshot above is a real browser capture of the completed inverse
result. No Windows security settings were changed.
