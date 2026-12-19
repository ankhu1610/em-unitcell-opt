# Two edge inverse design

Implementation added 13 November 2026. Validation is pending; the user requested
implementation before further failure investigation. This is not a new validated
solver release. Historical spectra and the numerical PWE evaluator are unchanged.

Studio inverse inputs are f1 = maximum of band 1 on the sampled path and f2 =
minimum of band 2, in GHz. Require 0 < f1 < f2. Both edges, rather than width alone,
must match. The legacy width-only API remains available for archived clients.

The new optimizer is bounded trust-region reflective least squares on two edge
residuals. Its Jacobian uses fresh finite-difference PWE evaluations with an
absolute normalized step of 0.001. This provisional step needs sensitivity
testing. Search allows 36 distinct M20 calls including probes; final M20/M25
checks are additional. It retains the best maximum-edge-error candidate and
returns unresolved if the internal 0.01 GHz criterion is not reached.

For each edge independently, M25 error must be <= 0.05 GHz and M20 error plus
M20-to-M25 change must be <= 0.05 GHz. The geometry is identical at both cutoffs.
This tolerance is per edge; it does not imply width error <= 0.05 GHz.
The atlas start selection in this new mode uses the nearest saved edge pair,
not the width-only interpolant. Manual initialization remains available.

VPC1 uses the returned down/up sides [L1,L2]; VPC2 uses [L2,L1]. The complementary
cell is assembled by the bulk valley evaluator, not forced into the original
inverse search box. No independent optimization of VPC2 is implied.

After an accepted result, run:

    python scripts/check_predicted_valleys.py results/studio_runs/JOB/result.json

This creates a separate results/predicted_valleys/UUID folder, copies the source
result, and invokes the existing independently assembled A/B, K/Kprime bulk
study with its M16/M20 and 7/13 meshes and unchanged thresholds. It outputs the
Berry plaquette plot and report. No Berry calculation runs merely by loading
Studio. The Studio result initially says topology not evaluated.

The plot shows finite-patch Berry flux; it is not a quantized global Chern number.
Opposite valley signs do not prove protection. Straight-interface confinement,
band connectivity, bend/disorder transmission and a physical slab model remain
separate required studies. There is deliberately no protection success badge.

Pending checks: finite-difference step convergence, feasible and unreachable
two-edge targets, rank-deficient edge Jacobians, budget/cancellation behaviour,
same-width shifted-frequency targets, API/browser regression, predicted-cell
Berry provenance and all historical scientific gates. Do not reuse old scalar
success rates as accuracy evidence for this new method.
