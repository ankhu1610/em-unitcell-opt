import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_gp_inverse_v1 import GP, kernel, separated

def test_kernel_positive_definite_and_lengthscales():
    x=np.random.default_rng(1).random((20,2)); t=np.array([-1.,-.5,0.,-8.])
    k=kernel(x,x,t)
    assert np.allclose(k,k.T)
    assert np.linalg.eigvalsh(k).min()>0
    assert np.allclose(np.diag(k),1.)

def test_gp_heldout_linear_response_and_uncertainty():
    x=np.random.default_rng(7).random((30,2))
    y=np.column_stack((300+5*x[:,0]-x[:,1],310+x[:,0]+4*x[:,1]))
    g=GP(x,y); q=np.array([[.4,.6],[.6,.4]])
    truth=np.column_stack((300+5*q[:,0]-q[:,1],310+q[:,0]+4*q[:,1]))
    assert np.max(abs(g.predict(q)-truth))<.05
    assert np.all(np.isfinite(g.predict(q,True)))
    assert np.all(g.predict(q,True)>=0)
    assert np.max(g.predict(x,True))<.01

def test_split_separation():
    pool=np.random.default_rng(4).random((1000,2)); used=[[0.,0.]]
    test=separated(pool,used,40); train=separated(pool,used+test,80)
    assert np.linalg.norm(np.array(test)[:,None]-np.array(train)[None,:],axis=2).min()>=.025
