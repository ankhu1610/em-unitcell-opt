import numpy as np
import pytest
from invdes.inverse.edge_target import solve_edges, assess_edges, target_edges

def record(x, cutoff=20, shift=0):
    a,b=300+10*x[0]+shift,320+10*x[1]+shift
    return dict(frequencies_GHz=[[a-1,b],[a,b+1]],cutoff=cutoff,
                normalized_x=list(x),sides_um=list(x))

def test_two_edges_recovered():
    answer=solve_edges(record,[303,327],[.5,.5])
    assert answer['matched']
    assert np.allclose(answer['x'],[.3,.7],atol=.001)

def test_same_width_shifted_interval_is_rejected():
    a=assess_edges(record([.5,.5]),record([.5,.5],25),[306,326])
    assert not a['matches_at_M25']

def test_changed_geometry_rejected():
    with pytest.raises(ValueError):
        assess_edges(record([.5,.5]),record([.6,.5],25),[305,325])

def test_outside_domain_unresolved():
    answer=solve_edges(record,[350,370],[.5,.5],budget=8)
    assert not answer['matched']
    assert answer['total_evaluation_calls']<=8

@pytest.mark.parametrize('values',[(0,2),(3,2),(2,2),(float('nan'),3),(True,3)])
def test_invalid_targets(values):
    with pytest.raises(ValueError): target_edges(*values)
