"""Isolated four-target, held-out-start two-edge experiment and Berry follow-up."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[key]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
from pathlib import Path
import sys,json,hashlib,time,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
from invdes.studio.service import StudioService, summarize_spectrum
from invdes.inverse.edge_target import edges,solve_edges,assess_edges
from invdes.inverse.quadrature_forward import QuadratureForward
from check_predicted_valleys import prepare
from check_valley_bulk import run as berry_run

def write(p,v):
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8');temp.replace(p)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    out=ROOT/'results'/('two_edge_validation_'+time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(exist_ok=False)
    service=StudioService(ROOT);gate=service._check_gate()
    # Preserve all the archived evidence used here plus the numerical solver.
    protected={}
    for folder in ['pure_pwe_atlas_validation_v1','pure_pwe_multistart_v1','energy_pwe_full_validation','valley_waveguide_feasibility_v1']:
        for p in (ROOT/'results'/folder).rglob('*'):
            if p.is_file(): protected[str(p.relative_to(ROOT))]=digest(p)
    for name in ['src/invdes/inverse/quadrature_forward.py','src/invdes/interface_pwe.py','src/invdes/radial_projector_quadrature.py']:
        protected[name]=digest(ROOT/name)
    cases=service.catalog
    manifest={'protocol':'two_edge_validation_v1','protected':protected,'gate':gate,
              'targets':[{'id':c['id'],'target_edges_GHz':edges(c['spectrum']).tolist()} for c in cases],
              'internal_tolerance_GHz':.01,'final_per_edge_tolerance_GHz':.05,
              'search_budget':36,'case_deadline_minutes':60,
              'initialization':'nearest other saved geometry in edge space; exclude target',
              'code_hashes':{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'src/invdes/inverse/edge_target.py',ROOT/'scripts/check_predicted_valleys.py']},
              'ml':False,'comsol_fitting':False}
    write(out/'manifest.json',manifest);fingerprint=digest(out/'manifest.json')
    summary={'status':'running','cases':[],'berry':None,'output':str(out)}
    write(out/'summary.json',summary);print(str(out),flush=True)
    for case in cases:
        target=edges(case['spectrum']); others=[c for c in cases if c['id']!=case['id']]
        seed=min(others,key=lambda c:np.linalg.norm(edges(c['search_spectrum'])-target))
        path=out/case['id'];path.mkdir();start=time.monotonic()
        def deadline():
            if time.monotonic()-start>3600: raise TimeoutError('Case deadline; completed checkpoints retained')
        forward=QuadratureForward(service.config,path,fingerprint,device='cuda',deadline_check=deadline)
        def evaluate(x):
            r=forward.evaluate(x,cutoff=20)
            write(path/'progress.json',{'x':list(x),'edges_GHz':edges(r).tolist(),'error_GHz':(edges(r)-target).tolist(),'elapsed_seconds':time.monotonic()-start})
            print(case['id'], 'edge error',edges(r)-target,flush=True)
            return r
        row={'id':case['id'],'target_edges_GHz':target.tolist(),'seed_id':seed['id']}
        try:
            search=solve_edges(evaluate,target,seed['spectrum']['normalized_x'])
            a=forward.evaluate(search['x'],cutoff=20);b=forward.evaluate(search['x'],cutoff=25)
            assessment=assess_edges(a,b,target)
            success=bool(search['matched'] and assessment['matches_at_M25'] and assessment['passes_empirical_refinement_guard'])
            result={**row,'success':success,'search':search,'assessment':assessment,
                    'spectrum':summarize_spectrum(b),'search_spectrum':summarize_spectrum(a)}
            write(path/'result.json',result)
            row.update(success=success,assessment=assessment,result_path=str(path/'result.json'),evaluations=search['total_evaluation_calls'])
        except Exception as exc:
            row.update(success=False,error=str(exc),traceback=traceback.format_exc());write(path/'failure.json',row)
        row['elapsed_seconds']=time.monotonic()-start;summary['cases'].append(row)
        changed=[name for name,sha in protected.items() if digest(ROOT/name)!=sha]
        if changed: raise RuntimeError('Protected files changed: '+repr(changed))
        write(out/'summary.json',summary)
    accepted=[c for c in summary['cases'] if c['success']]
    if accepted:
        selected=min(accepted,key=lambda c:c['assessment']['error_M25_GHz'])
        berry=prepare(Path(selected['result_path']));summary['berry']={'status':'running','case_id':selected['id'],'directory':str(berry)};write(out/'summary.json',summary)
        try:
            b=berry_run(berry/'config.json',berry/'bulk');summary['berry']['status']=b['status']
        except Exception as exc:
            summary['berry'].update(status='failed',error=str(exc));write(berry/'failure.json',{'error':str(exc),'traceback':traceback.format_exc()})
    summary['protected_hashes_unchanged']=all(digest(ROOT/name)==sha for name,sha in protected.items())
    summary['status']='complete';write(out/'summary.json',summary);service.close()
    print('COMPLETE',str(out),flush=True)
if __name__=='__main__':main()
