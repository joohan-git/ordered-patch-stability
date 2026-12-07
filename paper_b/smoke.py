"""Small numerical checks; these do not repeat the large production searches."""
import json
import numpy as np
import scipy.linalg as la
import scipy.sparse.linalg as sla
from .workspace import prepare
from .datasets import read

def check(family,work):
    work=prepare(work)
    if family=='nonlinear':
        import nonlinear_beam as beam
        points,weights=beam.quadrature()
        q=np.array([.001,.002,-.001,.002,0,.001,-.001,.001,0.])
        jet=beam.energy_jet(q,1.,1.,.01,points,weights)
        eps=1e-6;fd=np.empty(9)
        for i in range(9):
            d=np.zeros(9);d[i]=eps
            fd[i]=(beam.energy_jet(q+d,1.,1.,.01,points,weights)[0]-beam.energy_jet(q-d,1.,1.,.01,points,weights)[0])/(2*eps)
        error=float(la.norm(fd-jet[1:10])/la.norm(fd))
        assert error<1e-6,error
        return {'check':'nonlinear beam energy gradient','relative_error':error,'passed':True}
    if family=='l1d':
        import l1d_bridge as bridge
        rows=read('l1d_widths.csv');r=min(rows,key=lambda x:int(float(x['dof'])))
        value=bridge.case(r);error=abs(value['wR']/float(r['wR'])-1)
        assert error<1e-6,error
        return {'check':'transverse spectral width','net':r['net'],'wR':value['wR'],'relative_error':error,'passed':True}
    if family=='random':
        import t1_mechanics as mechanics
        from t1_search import sparse_inertia,eig
        c=dict(read('t1_draw.json')['cases'][0]);c.update(L=2,Rf=.34,div=2)
        f=mechanics.build(c)
        pv,U,res,_=eig(f,np.array([.125,.25,.375]),1)
        # A separate exact inertia example exercises the reference factorization.
        from scipy.sparse import diags
        inertia=sparse_inertia(diags([-1.,2.,3.],format='csr'))
        assert pv[0]>0 and inertia['negative']==1
        return {'check':'small composite eigenproblem and reference inertia','net':c['net'],'dof':f.ndof,'pressure':float(pv[0]*f.p0),'residual':res[0],'inertia':inertia,'passed':True}
    import wp_common as w
    f,p_h=w.frame('ncj')
    if family=='wavepacket':
        from wp_gram import Gram,ritz
        p,V=f.eigen(np.zeros(3),1,True)
        g=Gram(f);cells=g.window(4.)
        K,H=g.gram(np.zeros((1,3)),V[:,:1]);upper,_,rank=ritz(K,H)
        assert np.isfinite(upper) and upper>=p[0]*(1-1e-8)
        return {'check':'admissible Gamma optical wave packet','R':4.,'cells':cells,'rank':rank,'upper_over_ph':float(upper/p_h),'passed':True}
    if family=='l1a':
        from t1_domain import ball
        K,H,_,_=ball(f,3.)
        K=K.tocsc();lu=sla.splu(K)
        inv=sla.LinearOperator(K.shape,matvec=lu.solve)
        val,V=sla.eigsh(H,k=1,M=K,Minv=inv,which='LA',tol=1e-9,v0=np.ones(K.shape[0]))
        p=1/val[0];res=float(la.norm(K@V[:,0]-p*(H@V[:,0]))/la.norm(K@V[:,0]))
        assert p>0 and res<1e-7
        return {'check':'small rigidly clamped domain','dof':K.shape[0],'P_over_ph':float(p/p_h),'residual':res,'passed':True}
    import fast_bloch
    checks=fast_bloch.install(f)
    from l1b_run import grid
    roots=[float(f.eigen(k,1)[0]) for k in grid(2)]
    assert min(roots)>0 and max(checks)<1e-8,checks
    if family=='l1c':
        from l1c_crystals import schur
        f.affine_matrices();C=schur(f.affineK,9)
        assert la.norm(C-C.T)/la.norm(C)<1e-8
    return {'check':'Bloch grid and cached-operator agreement'+(' with acoustic Schur complement' if family=='l1c' else ''),'grid_points':len(roots),'minimum_over_ph':min(roots)/p_h,'operator_errors':checks,'passed':True}
