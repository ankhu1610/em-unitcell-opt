# Pure PWE speed optimization plan

Recorded 13 November 2026 for the L1 and L2 inverse design with two target band edges. The user authorized performance work **after all four current test cases pass**. Until that condition is verified, this is a research and implementation queue; the running solver and benchmark remain unchanged.

The first priority is to expose the analytical derivatives of each band edge to the existing bounded optimizer. Then measure and reduce repeated assembly, eigensolver and checkpoint costs. More substantial changes to the search or eigensolver require separate comparisons against the preserved baseline.

## Start condition and preservation

The baseline is [the four-case validation](../results/two_edge_validation_20261113_094209/summary.json), with settings frozen in its [manifest](../results/two_edge_validation_20261113_094209/manifest.json). Completion of the worker is not sufficient: its summary can say `complete` even when a case failed.

Before implementing speed changes, verify all of the following from saved evidence:

1. All four target IDs have successful results. Each search meets its original 0.01 GHz internal criterion. At the identical geometry, each edge has M25 error at most 0.05 GHz and M20 error plus M20-to-M25 change at most 0.05 GHz.
2. The scheduled Berry follow-up has finished and its frozen bulk-screen checks pass. The current protocol evaluates one selected accepted VPC1/VPC2 pair, not four pairs. Preserve independently calculated cells, valleys, meshes and cutoffs.
3. Protected source and historical-result hashes match the original manifest. A retry must preserve the original failure and link to separate recovery evidence with the same targets, initialization and numerical settings.
4. No worker is still using source files that a proposed edit could affect. Use separate versioned modules and output directories rather than editing the validated evaluator.

At this planning snapshot, the saved worker status is `running`. Successful cases: **1/4**. Recorded failures: **1**. The Berry entry is not yet recorded. **Optimization implementation has not started.** This snapshot must be refreshed from the live evidence before continuing.

Case 1's checkpoint replacement error is an infrastructure failure, not proof that its requested frequencies are infeasible. It requires a successful recovery before the four-case condition can pass. Baseline recovery is a separate prerequisite: preserve checkpoints, inspect them using their existing identity and integrity checks, and retry in a new output folder after the current worker finishes. If recovery needs an I/O repair, isolate and test that repair without changing the numerical method. Do not count a failed or unrun case as passed.

This file records conditional authorization and the continuation procedure. It does not install an unattended watcher or launch a performance experiment.

## Measured cost and expected first saving

Case 2 completed successfully with the following recorded costs:

| Work | Count | Minutes |
|---|---:|---:|
| Main M20 geometry evaluations | 5 | 10.09 |
| M20 finite-difference probe evaluations | 8 | 16.12 |
| Final M25 verification | 1 | 6.39 |
| Total wall time including overhead | | 32.63 |

Removing the derivative probes from this measured trajectory gives an illustrative **16.50 minute** total. The square basis contains 1681 modes at M20 and 2601 at M25.

The estimate assumes the analytical Jacobian follows an equally short successful trajectory with comparable per-evaluation costs. It is not a measured speedup or an estimate for every geometry, and excludes Berry computation. Savings from different proposals overlap and must not be multiplied together.

All thirteen Case 2 M20 evaluations placed the lower edge at path index 190 and the upper edge at index 90. This motivates testing active-wavevector search, but does not establish that every design has edges at K and M.

## Optimization inventory

Priority A addresses measured redundant work. Priority B targets the expensive numerical kernels. Priority C changes the search strategy and needs broader scientific checks. Priority D is exploratory and should proceed only if profiling justifies its cost. These are the relevant candidates identified so far, not a guarantee that each one will help.

| ID | Priority | Candidate | Expected benefit and required evidence |
|---|---|---|---|
| A1 | A | Analytical Jacobian of both edges | Remove full-path finite-difference probes on reliable smooth branches. Verify both rows individually against finite differences. |
| A2 | A | Phase-level timing | Separate quadrature, projector setup, tensor assembly, eigensolves, derivative work, CPU cross-checks, transfers and checkpoint writes. Record cold and warm timings. |
| A3 | A | Reuse inverse or factorization | The material matrix inverse is needed in tensor assembly and sensitivities. Reuse an identical computed object in a separate evaluator; check numerical equivalence. |
| A4 | A | Cache geometry-independent arrays | Share reciprocal indices, differences, path coordinates, quadrature nodes and fixed projectors across cases for identical settings. Hash all dependencies and bound memory. |
| A5 | A | Exact-result cache | Reuse only exactly matching geometry, solver version, settings, cutoff and path with passing integrity checks. Never round L1/L2 to manufacture a cache hit. Report cached and fresh timings separately. |
| A6 | A | Robust checkpoint writes | Add bounded retry for transient sharing errors, unique temporary files and single-writer ownership. Test interrupted and resumed writes. Do not suppress permanent errors or discard checkpoint evidence. |
| A7 | A | Cheaper checkpoint representation | Profile the repeated serialization and hashing of growing JSON. Compare an append journal or segmented records plus atomic summary, with equivalent integrity and recoverability. Do not simply checkpoint less frequently. |
| A8 | A | Compute derivatives when needed | Separate spectrum, spectrum-with-Jacobian and final-verification requests. Avoid unused shape derivatives on ordinary rejected trials or final checks while retaining every required diagnostic. |
| B1 | B | Selected low eigenpairs | Benchmark a small-block iterative Hermitian solver against the full dense eigensolve. Check lowest-mode ordering as well as residuals and retain a dense fallback. |
| B2 | B | Eigenvector warm starts | Seed the iterative solver with nearby wavevector or previous-geometry subspaces. Keep extra guard modes, orthonormalize and handle crossings. Warm vectors are guesses, never accepted spectra. |
| B3 | B | Physics-based preconditioning | Compare diagonal kinetic or homogeneous-medium preconditioners and robust restarts. Regularize near-zero denominators in the preconditioner only; keep the actual operator unchanged. |
| B4 | B | CPU and GPU solver selection | Compare complex128 GPU dense solves with CPU subset solves and iterative candidates at each relevant cutoff. Select by measured validated latency, not utilization percentage. |
| B5 | B | GPU allocation and transfer reuse | Keep immutable arrays on device, reuse buffers and reduce avoidable host synchronizations. Preserve fail-fast diagnostics and synchronize timing measurements correctly. |
| B6 | B | Small batches of wavevectors | Benchmark bounded batches or streams against the serial baseline with measured peak memory. A single GPU can slow down under excessive concurrency. |
| B7 | B | Exact polynomial assembly in k | For a fixed geometry, expand the quadratic dependence of the operator on kx and ky into reusable matrix coefficients. Compare memory and assembly time against current broadcasting. |
| B8 | B | Controlled CPU threading | Benchmark thread counts for tensor assembly and CPU cross-checks. Coordinate BLAS threads and worker counts to prevent oversubscription. Do not change thread settings in the running worker. |
| B9 | B | Task scheduling | Profile one GPU owner with CPU preparation versus independent workers. Parallelize only independent work with isolated outputs; preserve deterministic case identity and timing attribution. |
| B10 | B | Berry execution | Benchmark bounded CPU patch workers or a validated GPU backend. Keep VPC1/VPC2 and K/Kprime independently solved and retain existing mesh/cutoff comparisons. |
| C1 | C | Active wavevector constraints | Search using current extrema and nearby points, periodically scan all 281 points, add newly limiting extrema and repeat. Final acceptance always uses the full prescribed path. |
| C2 | C | Condition-aware trust regions | Use the two-edge Jacobian's singular values to detect poorly determined directions. Compare scaling and damping without changing target tolerances or geometry bounds. |
| C3 | C | Treatment of tied extrema | Include competing active modes/points in a constrained or nonsmooth subproblem rather than using an unreliable single derivative. Verify full-path edges after each accepted candidate. |
| C4 | C | SQP or constrained minimax search | Compare a bounded constrained formulation minimizing maximum edge error with the existing least-squares method, using the same evaluator and budget. Count physical solves, not just iterations. |
| C5 | C | Secant Jacobian reuse | If analytical derivatives are expensive, test safeguarded Broyden-type updates with exact refresh on poor predictions or active-set changes. This is numerical iteration, not ML training. |
| C6 | C | Coarse proposals followed by refinement | Explore lower-cutoff or sparse-path proposals only as a separate search experiment. Promote candidates to unchanged full M20/M25 checks; never accept a coarse result as verified. |
| C7 | C | Target continuation | For nearby user requests, predict a new start using a previously verified design and its local Jacobian, then solve fresh physics. Evaluate separately from anchor-free benchmarks. |
| C8 | C | More useful saved starts | Rank compatible PWE starts in two-edge space with conditioning and boundary diagnostics. Hold out target geometries in validation; do not merge incompatible formulations or COMSOL spectra. |
| C9 | C | Avoid repeatedly unproductive searches | Detect local stagnation, rank deficiency and bound-limited residuals to return unresolved or switch starts under a fixed budget. These diagnostics do not certify global infeasibility. |
| D1 | D | Matrix-free operator action | First apply the same dense tensor blocks without materializing the k-dependent operator; later investigate structured convolution only if algebraically valid. Inverse material matrices and projector products are not automatically simple FFT convolutions. |
| D2 | D | Certified symmetry reuse | Derive reciprocal, time-reversal or cell-exchange mappings for this geometry and discretization before reusing any solves. Retain the independent Berry checks in the current validation protocol. |
| D3 | D | Newton curvature or adjoint formulations | Investigate only if first-order steps remain costly or unreliable. There are just two design variables, so Hessian or adjoint infrastructure may cost more than it saves. |
| D4 | D | Alternative reciprocal basis or quadrature | Treat hexagonal/symmetry-adapted bases and adaptive quadrature as new numerical formulations with new convergence studies. They cannot silently replace the validated cutoff or projector definition. |
| D5 | D | Hardware capacity | Consider additional GPUs, memory or higher FP64 throughput only after profiling a validated efficient implementation. Hardware purchases and new dependencies require separate decisions. |

## Analytical two-edge derivatives

Define F(L) = [max_k f_band1(k,L), min_k f_band2(k,L)] on the prescribed sampled path. For simple isolated modes and unique active extrema, the derivative of each edge is the derivative of its active mode at its active wavevector.

For the standard Hermitian eigenproblem A(k,L)u = lambda u with u* u = 1, use d(lambda)/dLj = u* (dA/dLj) u. Apply the existing frequency conversion and shape derivatives consistently. The material inverse contribution obeys d(E inverse) = -E inverse (dE) E inverse. The fixed radial projector assumption must match the exact implementation being differentiated.

The required Jacobian has rows [d(f_lower)/dL1, d(f_lower)/dL2] and [d(f_upper)/dL1, d(f_upper)/dL2]. The existing evaluator forms their difference for gap width; retain both rows in the new implementation. For normalized design coordinates xj, multiply column j by the corresponding physical interval width.

Verify interior and bound-adjacent geometries using central and one-sided finite differences at several step sizes. Compare absolute error when a derivative is near zero. Check both edges separately: an accurate difference of derivatives does not prove that each derivative is accurate. Freeze derivative-test limits before evaluating the new implementation; do not choose them from the observed errors. Keep ties, mode separation and active-set switching explicit, with a finite-difference or constrained fallback.

Integrate the verified Jacobian with the existing trust-region reflective method before comparing alternative optimizers. SciPy accepts a callable Jacobian and bounded variables. [SciPy least squares documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html)

## Low eigenpair acceleration

The current CUDA routine calls a full Hermitian eigendecomposition and then retains two modes. A partial method should compute enough low modes to preserve separation diagnostics and detect crossings. Initial subspaces from neighboring solves and preconditioners are candidates for reducing iterations; neither guarantees faster convergence. [SciPy LOBPCG documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lobpcg.html)

Before replacing the dense path, compare full-path frequencies at both cutoffs on diverse frozen geometries, including small gaps, boundary geometries and difficult mode separations. Require the existing residual, Hermiticity, CPU/device and active-edge agreement checks. A small residual alone does not establish that an iterative solver found the lowest modes. Validate ordering against dense reference solves, record restarts and fallback rates, and preserve a deterministic dense fallback for failures.

GPU batching, polynomial assembly and matrix-free application are alternative or complementary choices, not independent promised speed factors. Measure them separately before combining them.

## Evaluation sequence after the baseline passes

1. Save a readiness report linking all four passes, Berry evidence, manifests and protected-hash checks. Record exact source and environment versions. Take a fresh protection inventory covering the baseline solver, targets, configuration and all prior results used as evidence.
2. Add timing in a separate runner and freeze a performance comparison protocol. Record warm-up policy, repeat count, case order, numerical equivalence limits and the required wall-time improvement before optimized measurements. Reuse compatible baseline spectra as scientific references, but measure reference timing fairly rather than mixing cold and warm runs.
3. Implement A1 in separate source files. Validate its derivatives and failure paths before inverse runs. Compare the same four targets and starts under the original budgets, then add frozen independent targets and different starts to assess generalization.
4. Implement useful A3 to A8 items one at a time. Retain the baseline output schema or provide a separately versioned schema with explicit cache invalidation. Do not migrate or rewrite historical checkpoints in place.
5. Benchmark B1 to B10 in small controlled experiments. Promote only changes that preserve numerical gates and improve total verified latency. Avoid launching competing heavy benchmarks alongside an active baseline run.
6. Test C1 to C9 only after the evaluator improvements are understood. Separate proposal-time savings from final verification cost and report unresolved cases. D items require a specific measured bottleneck and an experiment protocol before implementation.
7. Run the maintained physics suite and the relevant new scientific checks before promotion; run the complete suite before any commit. Stop on unexplained failures. Keep the previous implementation callable for comparison and rollback.

The primary metric is wall-clock time to a successfully verified design, including search, retries, fresh M25 checks and required Berry work. Also report successful cases over attempted cases, median and worst latency, distinct PWE calls, k-point eigensolves, cache hits, per-edge errors, refinement guards, memory, derivative reliability and fallback frequency. Report optimizer-only and Berry-only latency separately so a faster stage cannot conceal a slower whole workflow.

## Fixed requirements

- Pure PWE only: no ML training, learned residuals, COMSOL execution or COMSOL spectral fitting.
- Preserve float64/complex128, physical geometry/material definitions and the polarization convention. Do not switch to mixed precision for speed.
- Keep the final full prescribed path, both cutoffs, per-edge acceptance criteria and frozen scientific diagnostics. Search proposals may be cheaper only in separately declared experiments with the original final verifier.
- Maintain protected hashes, source/config provenance, deterministic seeds, exact cache identity and recoverable checkpoints. Never edit completed validation evidence to match a new implementation.
- Retain independent VPC1/VPC2 Berry calculations and frozen topology screening criteria. Finite-patch Berry evidence does not prove topological protection.
- Treat local convergence, sampled-path gaps, and a small four-case benchmark as their stated scopes; none establishes global feasibility, a full-zone gap or continuum accuracy.

## Evidence and continuation files

- [Case 2 cost analysis](../results/two_edge_performance_review_20261113/case2_cost_analysis.json)
- [Planning state and source hashes](../results/two_edge_optimization_plan_20261113/plan_state.json)
- [Evidence recording script](../results/two_edge_optimization_plan_20261113/record_plan_evidence.py)
- [Current two-edge implementation](../src/invdes/inverse/edge_target.py)
- [Validated evaluator to preserve](../src/invdes/inverse/quadrature_forward.py)
- [CUDA dense eigensolver](../scripts/benchmark_pwe_cuda.py)
- [Two-edge protocol](TWO_EDGE_INVERSE.md)

At continuation, read this plan and the latest validation summary; the planning snapshot is not a live status feed. Recheck the start condition from actual result files, not only summary flags. If any case or scientific gate fails, preserve its evidence and resolve the baseline issue rather than weakening the condition. Once all conditions pass, the user's authorization covers starting the first isolated optimization comparison without another permission question.
