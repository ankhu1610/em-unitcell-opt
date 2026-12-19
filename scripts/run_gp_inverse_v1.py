"""User-authorized isolated GP experiment; unchanged PWE and edge acceptance."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[key]='2'
import sys, json, csv, hashlib, time, argparse
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from invdes.inverse.quadrature_forward import QuadratureForward
from invdes.inverse.edge_target import edges, solve_edges, assess_edges
from validate_energy_pwe_full import atomic_json

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def kernel(a,b,t):
    r=np.sqrt(np.sum(((a[:,None]-b[None,:])/np.exp(t[:2]))**2,axis=2))
    z=np.sqrt(5)*r
    return np.exp(2*t[2])*(1+z+z*z/3)*np.exp(-z)

class GP:
    def __init__(self,x,y):
        self.x=np.asarray(x,float); y=np.asarray(y,float)
        self.mean=y.mean(0); self.scale=np.maximum(y.std(0),1e-9); self.models=[]
        for v in ((y-self.mean)/self.scale).T:
            def objective(t,save=False):
                k=kernel(self.x,self.x,t)+np.eye(len(x))*(1e-9+np.exp(2*t[3]))
                c=cho_factor(k,lower=True); alpha=cho_solve(c,v)
                return (c,alpha) if save else float(.5*v@alpha+np.log(np.diag(c[0])).sum())
            fits=[minimize(objective,[np.log(l),np.log(l),0,-8],method='L-BFGS-B',
                bounds=[(-5,3),(-5,3),(-4,4),(-12,-2)]) for l in (.15,.5,1.)]
            fit=min(fits,key=lambda r:r.fun)
            if not np.isfinite(fit.fun): raise ValueError('GP fit failed')
            self.models.append((fit.x,*objective(fit.x,True)))
    def predict(self,q,uncertainty=False):
        q=np.atleast_2d(q); means=[]; variances=[]
        for i,(t,c,alpha) in enumerate(self.models):
            k=kernel(q,self.x,t); means.append(self.mean[i]+self.scale[i]*(k@alpha))
            variances.append(self.scale[i]**2*np.maximum(0,np.exp(2*t[2])-np.sum(k*cho_solve(c,k.T).T,axis=1)))
        return np.array(variances).T if uncertainty else np.array(means).T

def separated(pool,used,n):
    selected=[]
    for p in pool:
        if np.min(np.linalg.norm(np.asarray(used+selected)-p,axis=1))>=.025:
            selected.append(p.tolist())
            if len(selected)==n:return selected
    raise ValueError('Insufficient separated candidates')

def main(run=False):
    out=ROOT/'results/gp_inverse_v1'; out.mkdir(exist_ok=True)
    analysis=ROOT/'results/response_sampling_plan_20261112_final'
    old=list(csv.DictReader((analysis/'pwe_geometry_summary.csv').open()))
    dev=read(ROOT/'results/atlas_pilot_40_v1/development_labels.json')['rows']
    existing=[dict(normalized_x=[float(r['x1']),float(r['x2'])],
        evaluation_path=r['evaluation_path']) for r in old]+dev
    assert len(existing)==84
    x=np.array([r['normalized_x'] for r in existing]); y=[]
    sources={}
    for row in existing:
        p=Path(row['evaluation_path']); record=read(p)
        if record.get('payload_sha256')!=QuadratureForward._payload_hash(record):
            raise ValueError('Existing checkpoint integrity mismatch: '+str(p))
        y.append(edges(record)); sources[str(p)]=sha(p)
    y=np.array(y)
    config_path=ROOT/'configs/pure_pwe_math_inverse_v1.json'; config=read(config_path)
    paths=[config_path,Path(__file__),analysis/'pwe_geometry_summary.csv',ROOT/'results/atlas_pilot_40_v1/development_labels.json']
    paths+=list((ROOT/'src/invdes').rglob('*.py'))
    paths+=list((ROOT/'scripts').glob('*.py'))
    sources.update({str(p):sha(p) for p in paths})
    prior_test=read(ROOT/'results/atlas_pilot_40_v1/test_labels.json')['rows']
    used=x.tolist()+[r['normalized_x'] for r in prior_test]
    pool=qmc.Sobol(2,scramble=True,seed=20261116).random_base2(14)
    test=separated(pool,used,40); development=separated(pool,used+test,80)
    protocol=dict(seed=20261116,existing=84,new_development=100,new_test=40,
        development=development,test=test,source_hashes=sources,forward=config,
        kernel='Matern52 ARD, two independent standardized outputs',
        acquisition='two batches of ten: summed physical edge variance, minimum separation .025',
        acceptance='unchanged assess_edges .05 GHz; solve_edges .01 GHz, four total M20 calls',
        benchmark_test_indices=list(range(0,40,4)),scope='sampled-path TE, no continuum/fabrication certificate',
        authorization='User explicitly authorizes GP and 140 new geometries; supersedes old no-ML scope')
    fp=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    if (out/'protocol.json').exists():
        if read(out/'protocol.json')!=protocol: raise ValueError('Frozen protocol changed')
    else: atomic_json(out/'protocol.json',protocol)
    model=GP(x,y)
    atomic_json(out/'initial_fit.json',dict(training_count=84,training_rmse_GHz=np.sqrt(np.mean((model.predict(x)-y)**2,axis=0)).tolist(),note='Training error only, not validation'))
    if not run: return
    lock=out/'run.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    def verify():
        for p,h in sources.items():
            if sha(p)!=h:raise ValueError('Protected input changed: '+p)
    rows=[]
    def status(phase,**kw):atomic_json(out/'status.json',dict(phase=phase,completed_new=len(rows),**kw))
    evaluator=QuadratureForward(config,out/'dataset',fp,'cuda',verify)
    def evaluate(p,split,i):
        status('generating',split=split,index=i)
        v=evaluator(p,cutoff=20)
        row=dict(normalized_x=list(p),edges_GHz=edges(v).tolist(),split=split,index=i,evaluation_path=v['evaluation_path'])
        rows.append(row); atomic_json(out/'labels.json',dict(rows=rows));print(split,i,flush=True)
        return row
    try:
        for i,p in enumerate(development):evaluate(p,'development',i)
        for batch in range(2):
            xx=np.vstack([x,[r['normalized_x'] for r in rows]])
            yy=np.vstack([y,[r['edges_GHz'] for r in rows]])
            model=GP(xx,yy); acquisition=out/f'acquisition_{batch}.json'
            if acquisition.exists():chosen=read(acquisition)
            else:
                scores=model.predict(pool,True).sum(axis=1)
                chosen=separated(pool[np.argsort(-scores,kind='stable')],used+test+[r['normalized_x'] for r in rows],10)
                atomic_json(acquisition,chosen)
            for j,p in enumerate(chosen):evaluate(p,'development',80+batch*10+j)
        xx=np.vstack([x,[r['normalized_x'] for r in rows]]); yy=np.vstack([y,[r['edges_GHz'] for r in rows]])
        model=GP(xx,yy); rbf=RBFInterpolator(xx,yy,kernel='thin_plate_spline',degree=1,smoothing=.02)
        atomic_json(out/'model_freeze.json',dict(x=xx.tolist(),y=yy.tolist(),gp_hyperparameters=[m[0].tolist() for m in model.models],test_predictions=model.predict(test).tolist(),rbf_predictions=rbf(test).tolist()))
        for i,p in enumerate(test):evaluate(p,'test',i)
        cases=[]
        starts=qmc.Sobol(2,scramble=True,seed=16).random_base2(4)
        for i in protocol['benchmark_test_indices']:
            target=np.array(rows[100+i]['edges_GHz'])
            if target[1]<=target[0]:
                cases.append(dict(index=i,status='no_positive_gap'));continue
            for arm in (['gp','rbf'] if i//4%2==0 else ['rbf','gp']):
                caseout=out/f'benchmark_{i}_{arm}'; resultpath=caseout/'result.json'
                if resultpath.exists(): cases.append(read(resultpath));continue
                status('benchmark',index=i,arm=arm); began=time.perf_counter()
                predict=model.predict if arm=='gp' else rbf
                def loss(z):return float(np.sum(((predict(np.atleast_2d(z))[0]-target)/.05)**2))
                proposals=[minimize(loss,z,method='L-BFGS-B',bounds=[(0,1),(0,1)]) for z in starts]
                start=min(proposals,key=lambda r:r.fun).x
                forward=QuadratureForward(config,caseout,fp+f'_{i}_{arm}','cuda',verify)
                resumed=forward.output.exists()
                search=solve_edges(lambda z:forward(z,cutoff=20),target,start,budget=4)
                a=forward(search['x'],cutoff=20); b=forward(search['x'],cutoff=25)
                assessment=assess_edges(a,b,target,.05)
                case=dict(index=i,arm=arm,target=target.tolist(),search=search,assessment=assessment,
                    elapsed_seconds=time.perf_counter()-began,timing_eligible=not resumed,
                    success=bool(search['matched'] and assessment['matches_at_M25'] and assessment['passes_empirical_refinement_guard']))
                atomic_json(resultpath,case);cases.append(case)
                atomic_json(out/'benchmarks.json',cases)
        verify();status('complete',cases=len(cases))
    except BaseException as e:
        status('stopped',error=repr(e));raise
    finally:lock.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');main(p.parse_args().run)
