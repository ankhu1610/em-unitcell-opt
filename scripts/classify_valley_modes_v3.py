"""User-authorized overlap classification of saved v2 modes; no old edits.

Reuses the original 0.9 overlap and 0.1 uniqueness margin. This is a revised
classification analysis of existing data, not independent new physics evidence.
"""
from pathlib import Path
import sys,json,hashlib,copy
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from invdes.valley_interface_diagnostics import local_field_signature
from assess_valley_convergence_v2 import assess

def main():
    source=ROOT/'results/valley_interface_convergence_v2'
    out=ROOT/'results/valley_mode_classification_v3';out.mkdir(exist_ok=True)
    data=json.loads((source/'results.json').read_text())
    protocol={'source_sha256':hashlib.sha256((source/'results.json').read_bytes()).hexdigest(),
      'anchor':'N6 R24, one mode per wall; all candidate modes compete by local complex-field overlap',
      'overlap_squared_min':0.9,'runner_up_margin_min':0.1,
      'scope':'Reclassification of saved three-wavevector evidence, not continuous-range or new independent physics validation'}
    p=out/'protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise RuntimeError('Protocol mismatch')
    p.write_text(json.dumps(protocol,indent=2))
    selected=copy.deepcopy(data);records=[];anchors={};cache={}
    def signatures(run,row,wall):
        key=(run['N'],run['cutoff'],row['kx_fraction'],wall)
        if key not in cache:
            z=np.load(source/row['vectors_file'])
            cache[key]=np.array([local_field_signature(z['indices'],v,run['N'],wall,nx=96,ny=257) for v in z['vectors'].T])
        return cache[key]
    anchor=next(r for r in data['runs'] if (r['N'],r['cutoff'])==(6,24))
    for row in anchor['rows']:
        for wall in (0,1):
            idx=[i for i,m in enumerate(row['modes']) if m['dominant_wall']==wall]
            if len(idx)!=1:raise RuntimeError('Anchor is ambiguous')
            anchors[row['kx_fraction'],wall]=signatures(anchor,row,wall)[idx[0]]
    for run,newrun in zip(data['runs'],selected['runs']):
        for row,newrow in zip(run['rows'],newrun['rows']):
            scores=np.array([abs(signatures(run,row,w).conj()@anchors[row['kx_fraction'],w])**2 for w in (0,1)])
            walls,columns=linear_sum_assignment(-scores)
            chosen=[]
            for wall,index in zip(walls,columns):
                others=np.delete(scores[wall],index)
                margin=float(scores[wall,index]-max(others,default=0))
                ok=bool(scores[wall,index]>=.9 and margin>=.1)
                records.append({'N':run['N'],'cutoff':run['cutoff'],'k':row['kx_fraction'],'wall':int(wall),
                  'selected_index':int(index),'overlap_squared':float(scores[wall,index]),'runner_up_margin':margin,'passed':ok,
                  'all_candidate_scores':scores[wall].tolist()})
                chosen.append(int(index))
            z=np.load(source/row['vectors_file'])
            dest=out/row['vectors_file'];dest.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest,indices=z['indices'],vectors=z['vectors'][:,chosen])
            newrow['modes']=[copy.deepcopy(row['modes'][i]) for i in chosen]
            newrow['excluded_from_branch_assignment']=[m for i,m in enumerate(row['modes']) if i not in chosen]
    continuity=[]
    for run in data['runs']:
        ordered=sorted(run['rows'],key=lambda x:x['kx_fraction'])
        for left,right in zip(ordered,ordered[1:]):
            for w in (0,1):
                def index(row):return next(r['selected_index'] for r in records if (r['N'],r['cutoff'],r['k'],r['wall'])==(run['N'],run['cutoff'],row['kx_fraction'],w))
                u=signatures(run,left,w)[index(left)];v=signatures(run,right,w)[index(right)]
                overlap=float(abs(np.vdot(u,v))**2)
                continuity.append({'N':run['N'],'cutoff':run['cutoff'],'wall':w,'from_k':left['kx_fraction'],'to_k':right['kx_fraction'],'overlap_squared':overlap,'passed':overlap>=.9})
    result=assess(selected,out)
    passed=all(r['passed'] for r in records+continuity)
    summary={'status':'supported_at_tested_points' if passed and result['all_gates_pass'] else 'inconclusive',
      'protocol':protocol,'assignments':records,'wavevector_continuity':continuity,'physical_assessment':result,
      'classification_checks_pass':passed,'historical_v2_status':data['assessment']['status']}
    (out/'results.json').write_text(json.dumps(summary,indent=2))
    lines=['# Same-pair mode classification','',f"Result: **{summary['status']}**.",'',
      'This revised analysis uses saved complex fields. It preserves the original inconclusive v2 result and does not count reused data as independent validation.', '',
      f"Assignments passing: {sum(r['passed'] for r in records)}/{len(records)}. Adjacent-wavevector continuity checks passing: {sum(r['passed'] for r in continuity)}/{len(continuity)}.",'',
      '| kx a/(2π) | Wall | Frequency GHz | Physical checks pass |','|---|---|---:|---|']
    for m in result['modes']:lines.append(f"| {m['kx_fraction']:.6f} | {m['wall']} | {m['frequency_GHz']} | {m['passed']} |")
    lines+=['','All additional states remain in the original dataset and in the selected-data record as excluded from branch assignment; they have not been deleted or declared numerical artifacts.', '',
      'Scope: the three tested wavevectors 0.30, 1/3 and 0.36, with the existing Fourier and width refinements. This does not certify every intervening wavevector, full-band connectivity, bend transmission, slab confinement or a fabricated interconnect.', '',
      '[Detailed classification evidence](results.json) · [Original field plots](../valley_interface_convergence_v2/report.html)']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    (out/'selected_data.json').write_text(json.dumps(selected,indent=2))
    print(json.dumps({'status':summary['status'],'assignment_checks':passed,'physical_checks':result['all_gates_pass'],'minimum_overlap':min(r['overlap_squared'] for r in records),'minimum_margin':min(r['runner_up_margin'] for r in records),'minimum_k_overlap':min(r['overlap_squared'] for r in continuity)},indent=2))

if __name__=='__main__':main()
