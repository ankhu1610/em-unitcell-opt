"""Fixed-geometry GP validation, using the unchanged PWE evaluator and gates."""
import hashlib
import time
import traceback
from pathlib import Path

import numpy as np
from invdes.studio.service import StudioService, checksum, summarize_spectrum, write_json
from invdes.inverse.edge_target import edges, assess_edges, solve_edges
from invdes.inverse.quadrature_forward import QuadratureForward


def assess_prediction(m20, m25, prediction, tolerance):
    if (m20['cutoff'] != 20 or m25['cutoff'] != 25
            or not np.array_equal(m20['sides_um'], m25['sides_um'])
            or not np.array_equal(m20['normalized_x'], m25['normalized_x'])
            or not np.allclose(m25['sides_um'], prediction['sides_um'], rtol=0, atol=1e-8)):
        raise ValueError('GP, M20 and M25 must describe the unchanged geometry')
    target = np.asarray(prediction['edges_GHz'], dtype=float)
    if target.shape != (2,) or not np.isfinite(target).all():
        raise ValueError('Invalid GP prediction')
    # Same per-edge rule as assess_edges, also defined when the signed gap <= 0.
    a, b = edges(m20), edges(m25)
    e20, e25, change = abs(a-target), abs(b-target), abs(b-a)
    return dict(edge_errors_M25_GHz=e25.tolist(), edge_refinement_changes_GHz=change.tolist(),
                edge_empirical_guards_GHz=(e20+change).tolist(), tolerance_GHz=float(tolerance),
                matches_at_M25=bool(np.all(e25 <= tolerance)),
                passes_empirical_refinement_guard=bool(np.all(e20+change <= tolerance)),
                continuum_accuracy_certified=False)


class GPStudioService(StudioService):
    def __init__(self, root, model, **kwargs):
        self.gp_model = model
        super().__init__(root, **kwargs)

    def validate_request(self, request):
        if not isinstance(request, dict) or 'verify_gp' not in request:
            return super().validate_request(request)
        if request['verify_gp'] is not True or request.get('mode') != 'forward':
            raise ValueError('GP verification requires forward mode and verify_gp=true')
        clean = super().validate_request({k:v for k,v in request.items() if k != 'verify_gp'})
        clean['verify_gp'] = True
        # Freeze the server's prediction, not client-supplied target values.
        clean['gp_prediction'] = self.gp_model.predict(clean['sides_um'])
        return clean

    def _run(self, job_id):
        job = self.jobs[job_id]
        inverse_check = job['request'].get('mode') == 'inverse' and 'target_edges_GHz' in job['request']
        if not job['request'].get('verify_gp') and not inverse_check:

            return super()._run(job_id)
        request, out = job['request'], job['out']

        def check():
            if job['cancel'].is_set():
                raise InterruptedError('Cancellation requested; checkpoints retained')
            if time.monotonic()-job['started'] >= request['runtime_minutes']*60:
                raise TimeoutError('Runtime budget reached; checkpoints retained')

        try:
            self._update(job, status='running')
            check()
            evidence = self._check_gate()
            if not evidence.get('passed'):
                raise ValueError('Scientific readiness checks did not pass')
            manifest = self._manifest(job, evidence)
            manifest['gp_model'] = self.gp_model.metadata
            manifest['verification_source_hashes'] = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in Path(__file__).parent.glob('*.py')}
            write_json(out/'manifest.json', manifest)
            fingerprint = checksum(manifest)
            import torch
            from invdes.utils import set_seed
            if request['device'] == 'cuda' and not torch.cuda.is_available():
                raise ValueError('CUDA unavailable; choose CPU')
            set_seed(0)
            forward = (self.evaluator_factory or QuadratureForward)(
                self.config, out, fingerprint, device=request['device'], deadline_check=check)
            x = (np.asarray(request['sides_um'])-self.bounds[:,0])/np.diff(self.bounds).ravel()
            pair = []
            for cutoff in (20, 25):
                check()
                identity = forward._identity_hash(forward._identity(x, cutoff))
                self._update(job, phase=f'GP verification: computing M{cutoff}',
                             current_cutoff=cutoff, current_evaluation=identity)
                spectrum = forward.evaluate(x.copy(), cutoff=cutoff)
                check()
                pair.append(spectrum)
                with self.lock:
                    job['evaluations'].append(dict(cutoff=cutoff, sides_um=spectrum['sides_um'],
                        gap_GHz=spectrum['gap_GHz'], elapsed_seconds=spectrum.get('elapsed_seconds',0),
                        cached=spectrum.get('cached',False)))
            if inverse_check:
                initial = assess_edges(*pair, request['target_edges_GHz'], self.tolerance)
                assessment = initial
                searched = False
                search = None
                if not (initial['matches_at_M25'] and initial['passes_empirical_refinement_guard']):
                    searched = True
                    # Limit correction to 5% of each allowed side-length interval.
                    lower = np.maximum(0., x-.05)
                    upper = np.minimum(1., x+.05)
                    width = upper-lower
                    def evaluate_local(z, cutoff=20):
                        point = lower+np.asarray(z)*width
                        check()
                        identity = forward._identity_hash(forward._identity(point, cutoff))
                        self._update(job, phase=f'Local correction: computing M{cutoff}',
                                     current_cutoff=cutoff, current_evaluation=identity)
                        value = forward.evaluate(point, cutoff=cutoff)
                        with self.lock:
                            job['evaluations'].append(dict(cutoff=cutoff, sides_um=value['sides_um'],
                                gap_GHz=value['gap_GHz'], elapsed_seconds=value.get('elapsed_seconds',0),
                                cached=value.get('cached',False)))
                        return value
                    search = solve_edges(evaluate_local, request['target_edges_GHz'],
                                         (x-lower)/width, tolerance=.01, budget=12)
                    pair = [evaluate_local(search['x'], cutoff) for cutoff in (20,25)]
                    assessment = assess_edges(*pair, request['target_edges_GHz'], self.tolerance)
                passed = assessment['matches_at_M25'] and assessment['passes_empirical_refinement_guard']
                result = dict(id=job_id, origin='fresh', mode='inverse',
                    source=f'results/studio_runs/{job_id}', scientific_fingerprint=fingerprint,
                    request=request, spectrum=summarize_spectrum(pair[1]),
                    search_spectrum=summarize_spectrum(pair[0]), assessment=assessment,
                    success=bool(passed), search=search, target_edges_GHz=request['target_edges_GHz'],
                    target_gap_GHz=request['target_gap_GHz'],
                    initial_assessment=initial, local_search_performed=searched,
                    local_radius_normalized=.05, correction_evaluation_budget=12,
                    vpc_pair=dict(VPC1_sides_um=pair[1]['sides_um'],VPC2_sides_um=pair[1]['sides_um'][::-1]))
                write_json(out/'result.json', result)
                self._update(job, status='complete', phase='Design verification complete', result=result)
                return
            assessment = assess_prediction(*pair, request['gp_prediction'], self.tolerance)
            passed = assessment['matches_at_M25'] and assessment['passes_empirical_refinement_guard']
            result = dict(id=job_id, origin='fresh', mode='forward',
                source=f'results/studio_runs/{job_id}', scientific_fingerprint=fingerprint,
                request=request, spectrum=summarize_spectrum(pair[1]),
                search_spectrum=summarize_spectrum(pair[0]), assessment=None, success=None,
                gp_verification=dict(prediction=request['gp_prediction'], assessment=assessment,
                                     passed=passed))
            write_json(out/'result.json', result)
            self._update(job, status='complete', phase='GP verification complete', result=result)
        except InterruptedError as exc:
            self._update(job, status='cancelled', phase='Cancelled at checkpoint', error=str(exc))
        except TimeoutError as exc:
            self._update(job, status='timed_out', phase='Runtime budget reached', error=str(exc))
        except Exception as exc:
            write_json(out/'failure.json', dict(error=str(exc), traceback=traceback.format_exc()))
            self._update(job, status='failed', phase='Verification failed', error=str(exc))
        finally:
            self._update(job, finished=time.monotonic())
            write_json(out/'status.json', self.snapshot(job_id))
