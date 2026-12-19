"""CPU-only contract tests; synthetic spectra are never published as evidence."""
import sys
import tempfile
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
from verification import GPStudioService, assess_prediction
from invdes.inverse.edge_target import assess_edges


def spectrum(cutoff, sides=(160.,110.), x=(.4,.4)):
    return dict(cutoff=cutoff, sides_um=list(sides), normalized_x=list(x),
                frequencies_GHz=[[300.,320.],[301.,321.]], gap_GHz=19.,
                path_parameters=[.1,.2], elapsed_seconds=.01)


class Model:
    metadata={}
    def predict(self,sides):
        return dict(sides_um=sides,edges_GHz=[301.,320.],signed_gap_GHz=19.,midpoint_GHz=310.5)


class Evaluator:
    def __init__(self,config,out,fingerprint,**kwargs):
        self.bounds=np.asarray(config['side_multiplier_bounds'])*config['a_um']/np.sqrt(3)
        self.check=kwargs['deadline_check']
    def _identity(self,x,cutoff): return str(cutoff)
    def _identity_hash(self,value): return value
    def evaluate(self,x,cutoff):
        self.check()
        return spectrum(cutoff,self.bounds[:,0]+x*np.diff(self.bounds).ravel(),x)


class TestVerification(unittest.TestCase):
    def test_inverse_acceptance_before_correction(self):
        for target, expected_search in (([301.,320.],False),([301.2,320.],True)):
            with tempfile.TemporaryDirectory() as directory:
                executor=ThreadPoolExecutor(max_workers=1)
                service=GPStudioService(ROOT,Model(),executor=executor,evaluator_factory=Evaluator,gate=lambda:dict(passed=True))
                service.root=Path(directory)
                service._manifest=lambda job,evidence:dict(gate=evidence)
                job=service.submit(dict(mode='inverse',target_edges_GHz=target,start='manual',sides_um=[160.,110.],device='cpu',runtime_minutes=1,acknowledge=True))
                executor.shutdown(wait=True)
                final=service.snapshot(job['id'])
                self.assertEqual(final['status'],'complete',final.get('error'))
                self.assertEqual(final['result']['local_search_performed'],expected_search)
                self.assertEqual(final['result']['success'],not expected_search)
                self.assertEqual([r['cutoff'] for r in final['evaluations'][:2]],[20,25])
                if not expected_search:
                    self.assertEqual(len(final['evaluations']),2)
                for row in final['evaluations']:
                    self.assertTrue(np.all(abs(np.array(row['sides_um'])-[160.,110.])<=np.diff(service.bounds).ravel()*.05+1e-8))
                service.close()

    def test_matches_existing_positive_gap_guard(self):
        a,b=spectrum(20),spectrum(25)
        b['frequencies_GHz'][0][1]+=.02
        pred=Model().predict(a['sides_um'])
        actual=assess_prediction(a,b,pred,.05)
        reference=assess_edges(a,b,pred['edges_GHz'],.05)
        for key in ('edge_errors_M25_GHz','edge_refinement_changes_GHz',
                    'edge_empirical_guards_GHz','matches_at_M25','passes_empirical_refinement_guard'):
            self.assertEqual(actual[key],reference[key])

    def test_refinement_can_fail_despite_M25_match(self):
        a,b=spectrum(20),spectrum(25)
        a['frequencies_GHz'][1][0]+=.04
        result=assess_prediction(a,b,Model().predict(a['sides_um']),.05)
        self.assertTrue(result['matches_at_M25'])
        self.assertFalse(result['passes_empirical_refinement_guard'])

    def test_geometry_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            assess_prediction(spectrum(20),spectrum(25,(161.,110.)),Model().predict([160.,110.]),.05)

    def test_signed_overlap_supported(self):
        a,b=spectrum(20),spectrum(25)
        for item in (a,b): item['frequencies_GHz']=[[300.,310.],[315.,320.]]
        self.assertTrue(assess_prediction(a,b,dict(sides_um=[160.,110.],edges_GHz=[315.,310.]),.05)['matches_at_M25'])

    def test_service_runs_exactly_M20_then_M25_and_saves(self):
        with tempfile.TemporaryDirectory() as directory:
            executor=ThreadPoolExecutor(max_workers=1)
            service=GPStudioService(ROOT,Model(),executor=executor,evaluator_factory=Evaluator,gate=lambda:dict(passed=True))
            service.root=Path(directory)
            service._manifest=lambda job,evidence:dict(gate=evidence)
            request=dict(mode='forward',verify_gp=True,sides_um=[160.,110.],device='cpu',runtime_minutes=1,acknowledge=True)
            job=service.submit(request)
            executor.shutdown(wait=True)
            final=service.snapshot(job['id'])
            self.assertEqual(final['status'],'complete',final.get('error'))
            self.assertEqual([e['cutoff'] for e in final['evaluations']],[20,25])
            self.assertTrue(final['result']['gp_verification']['passed'])
            self.assertTrue((service.root/f"results/studio_runs/{job['id']}/result.json").exists())
            service.close()

    def test_invalid_and_unacknowledged_requests_rejected(self):
        service=GPStudioService(ROOT,Model())
        try:
            request=dict(mode='forward',verify_gp=True,sides_um=[160.,110.],device='cpu',runtime_minutes=1,acknowledge=False)
            with self.assertRaises(ValueError): service.validate_request(request)
            request.update(acknowledge=True,sides_um=[0.,0.])
            with self.assertRaises(ValueError): service.validate_request(request)
            request.update(sides_um=[160.,110.],edges_GHz=[1.,2.])
            with self.assertRaises(ValueError): service.validate_request(request)
        finally: service.close()


if __name__=='__main__': unittest.main()
