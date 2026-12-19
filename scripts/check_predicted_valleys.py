"""Compute Berry patches for a successful two-edge Studio result and its partner.

Usage: python scripts/check_predicted_valleys.py results/studio_runs/JOB/result.json
Uses the existing frozen bulk thresholds; does not claim transport protection.
"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import argparse,json,uuid
from pathlib import Path
from check_valley_bulk import run, ROOT

def prepare(result_path):
    result=json.loads(result_path.read_text(encoding='utf-8'))
    if result.get('success') is not True or 'target_edges_GHz' not in result:
        raise ValueError('Require a successful independently checked two-edge result')
    import sys
    sys.path.insert(0,str(ROOT/'src'))
    from invdes.inverse.edge_target import assess_edges
    assessment=assess_edges(result['search_spectrum'],result['spectrum'],result['target_edges_GHz'])
    if not assessment['matches_at_M25'] or not assessment['passes_empirical_refinement_guard']:
        raise ValueError('Stored candidate fails edge checks')
    out=ROOT/'results/predicted_valleys'/uuid.uuid4().hex
    out.mkdir(parents=True,exist_ok=False)
    sides=result['spectrum']['sides_um']
    evidence={'cases':[{'case_id':'predicted','success':True,'assessment':{'sides_um':sides}}]}
    (out/'evidence.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    (out/'source_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    config=json.loads((ROOT/'configs/valley_bulk_v1.json').read_text())
    config.update(study='predicted_two_edge_valleys',domain_A_sides_um=sides,
                  validated_case_id='predicted',validated_evidence=str((out/'evidence.json').relative_to(ROOT)))
    config['source_result']=str((out/'source_result.json').relative_to(ROOT))
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result',type=Path)
    args=parser.parse_args()
    output=prepare(args.result)
    print('New Berry output:',output,flush=True)
    run(output/'config.json',output/'bulk')
