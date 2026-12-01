#!/usr/bin/env python3
"""Independent audit: use the original interaction matrix and log coordinates.
No import from explore.py. Output audit_checks.json and audit_checks.txt.
"""
from pathlib import Path
import json, random
import mpmath as mp
import numpy as np
from scipy.optimize import minimize
mp.mp.dps=100

def model(q,w,eta,D):
    t=mp.root(w,D)
    B=mp.matrix(q+1)
    for i in range(q+1):
        for j in range(q+1):
            B[i,j]=t*t if i==0 and j==0 else t if i==0 or j==0 else 1-eta if i==j else 1
    return B,t

def originals(v,B,D):
    q=B.rows-1
    r=mp.matrix([1]+[mp.exp(a) for a in v[:q]])
    c=mp.matrix([1]+[mp.exp(a) for a in v[q:]])
    p=mp.mpf(D)/(D-1)
    z=(r.T*B*c)[0]
    A=sum(a**p for a in r); C=sum(a**p for a in c)
    val=D*mp.log(z)-(D-1)*mp.log(A)-(D-1)*mp.log(C)
    alpha=[a**p/A for a in r]; beta=[a**p/C for a in c]
    P=mp.matrix([[r[i]*B[i,j]*c[j]/z for j in range(q+1)] for i in range(q+1)])
    return val,r,c,alpha,beta,P

def response(v,B,D):
    q=B.rows-1
    r=mp.matrix([1]+[mp.exp(a) for a in v[:q]])
    c=mp.matrix([1]+[mp.exp(a) for a in v[q:]])
    u=B*c; z=B*r
    return [(D-1)*mp.log(u[i]/u[0]) for i in range(1,q+1)]+[(D-1)*mp.log(z[i]/z[0]) for i in range(1,q+1)]

def hessian_case(q,w,eta,D,a,theorem=False):
    B,t=model(q,w,eta,D)
    # Exact rank-one support seed with positive leakage in log coordinates.
    hi=-(D-1)*mp.log(t)
    lo=hi-(D-1)*eta/(w+q)
    v=[hi if i<a else lo for i in range(q)]+[lo if i<a else hi for i in range(q)]
    for n in range(200):
        nv=response(v,B,D)
        if max(abs(b-c) for b,c in zip(v,nv))<mp.mpf('1e-85'):
            v=nv; break
        v=nv
    else: raise AssertionError('matrix iteration did not converge')
    val,r,c,alpha,beta,P=originals(v,B,D)
    # Direct edge row/column sums versus p-norm vertex marginals.
    assert max(abs(sum(P[i,j] for j in range(q+1))-alpha[i]) for i in range(q+1))<mp.mpf('1e-80')
    assert max(abs(sum(P[i,j] for i in range(q+1))-beta[j]) for j in range(q+1))<mp.mpf('1e-80')
    H=mp.matrix(2*q)
    for i in range(q):
        for j in range(q):
            H[i,j]=-mp.mpf(D)/(D-1)*(alpha[i+1]*(int(i==j)-alpha[j+1]))
            H[q+i,q+j]=-mp.mpf(D)/(D-1)*(beta[i+1]*(int(i==j)-beta[j+1]))
            H[i,q+j]=H[q+j,i]=D*(P[i+1,j+1]-alpha[i+1]*beta[j+1])
    # Independent numerical differentiation of the original norm objective.
    if not theorem:
        f=lambda *z: originals(list(z),B,D)[0]
        for i in range(2*q):
            for j in range(i,2*q):
                orders=[0]*(2*q); orders[i]+=1; orders[j]+=1
                dh=mp.diff(f,tuple(v),tuple(orders))
                assert abs(dh-H[i,j])<mp.mpf('1e-75')
    marg=alpha[1:]+beta[1:]
    normalized=mp.matrix([[(D-1)*H[i,j]/(D*mp.sqrt(marg[i]*marg[j])) for j in range(2*q)] for i in range(2*q)])
    eig=mp.eigsy(normalized,eigvals_only=True)
    assert max(eig)<mp.mpf('-0.25')
    # Necessary principal-minor bound, evaluated from original P and marginals.
    for i in range(1,q+1):
        assert (D-1)**2*(P[i,i]-alpha[i]*beta[i])**2 <= alpha[i]*beta[i]*(1-alpha[i])*(1-beta[i])*(1+mp.mpf('1e-70'))
    # The reduction to weighted cavity coordinates is checked separately.
    xx=[r[i]/(t*r[0]+sum(r[j] for j in range(1,q+1))) for i in range(1,q+1)]
    yy=[c[i]/(t*c[0]+sum(c[j] for j in range(1,q+1))) for i in range(1,q+1)]
    s=sum(x*y for x,y in zip(xx,yy))
    for i in range(q):
        assert abs(alpha[i+1]-xx[i]*(1-eta*yy[i])/(1-eta*s))<mp.mpf('1e-80')
    # Confirm direct covariance identity, including the soft diagonal term.
    for i in range(q):
        identity=-eta*xx[i]*yy[i]*(1-xx[i]-yy[i]+(1-eta)*s+eta*xx[i]*yy[i])/(1-eta*s)**2
        assert abs(identity-(P[i+1,i+1]-alpha[i+1]*beta[i+1]))<mp.mpf('1e-80')
    return {'q':q,'w':w,'eta':str(eta),'D':D,'a':a,'theorem_degree':theorem,
            'iterations':n+1,'phi':mp.nstr(val,18),
            'largest_normalized_Hessian_eigenvalue':mp.nstr(max(eig),12)}

def random_constants():
    rng=random.Random(3820979)
    maxlog=mp.ninf
    for n in range(200):
        q=rng.randrange(3,200)
        w=mp.mpf(2*q)+mp.mpf(rng.randrange(100000))/100
        eta=mp.power(10,-mp.mpf(rng.randrange(6000))/1000)
        M=w+q; L=M/eta
        d=mp.ceil(512*L*mp.log(64*L))
        le=-d*eta/(16*M)
        assert 2*mp.log(d)+le <= -mp.log(256)-2*mp.log(L)
        assert mp.log(6*d*eta*q/w**2)+le < -mp.log(2)-2*mp.log(M)
        assert mp.log(4*d*eta/w)+le/2 < -mp.log(2)
        assert mp.log(16*M/w)+le<0
        maxlog=max(maxlog,2*mp.log(d)+le+mp.log(256)+2*mp.log(L))
    return {'nonintegral_parameter_cases':200,'largest_log_ratio_in_smallness_bound':mp.nstr(maxlog,12)}

def adversarial_boxes():
    # Test off-stationary box corners, where the leakage upper bound is tightest.
    # Different implementation: differentiate the original B times a cavity vector.
    total=0
    largest=mp.mpf(0)
    for q in [3,5]:
        w=q*q-q
        for soft in [False,True]:
            eta=mp.mpf(1)/q if soft else mp.mpf(1)
            M=w+q; L=M/eta
            d=int(mp.ceil(512*L*mp.log(64*L))); D=d+1
            eps=mp.exp(-d*eta/(16*M)); h=mp.mpf(1)/(16*M)
            delta=eps/w; gamma=4*d*eta*mp.sqrt(eps)/w
            B,t=model(q,w,eta,D)
            splits=range(1<<q) if q==3 else [0,(1<<(q//2))-1]
            for split in splits:
                corners=range(1<<(2*q)) if q==3 else range(64)
                for corner in corners:
                    x=[]; y=[]
                    for i in range(q):
                        highx=bool(split&(1<<i))
                        x.append((mp.mpf(1)/w if corner&(1<<i) else h) if highx else
                                 (delta if corner&(1<<i) else mp.mpf(0)))
                        y.append((delta if corner&(1<<(q+i)) else mp.mpf(0)) if highx else
                                 (mp.mpf(1)/w if corner&(1<<(q+i)) else h))
                    pairnorm=mp.mpf(0)
                    for inputv,output_high_mask in [(y,split),(x,((1<<q)-1)^split)]:
                        cavity=mp.matrix([(1-sum(inputv))/t]+inputv)
                        u=B*cavity
                        v=mp.matrix([uu**d for uu in u])
                        denom=t*v[0]+sum(v[i] for i in range(1,q+1))
                        output=[v[i]/denom for i in range(1,q+1)]
                        deriv=mp.matrix(q)
                        for j in range(q):
                            du=[B[i,j+1]-B[i,0]/t for i in range(q+1)]
                            dv=[d*u[i]**(d-1)*du[i] for i in range(q+1)]
                            dden=t*dv[0]+sum(dv[i] for i in range(1,q+1))
                            for i in range(q):
                                deriv[i,j]=(dv[i+1]*denom-v[i+1]*dden)/denom**2
                        for i in range(q):
                            outhi=bool(output_high_mask&(1<<i))
                            assert (h<=output[i]<=mp.mpf(1)/w) if outhi else (0<=output[i]<=delta)
                            ow=mp.mpf(1) if outhi else mp.sqrt(eps)
                            row=mp.mpf(0)
                            for j in range(q):
                                # Input high exactly when same-index output is low.
                                iw=mp.sqrt(eps) if output_high_mask&(1<<j) else mp.mpf(1)
                                row+=abs(deriv[i,j])*iw/ow
                            assert row<=gamma*(1+mp.mpf('1e-80'))
                            pairnorm=max(pairnorm,row)
                    largest=max(largest,pairnorm/gamma)
                    total+=1
    return {'off_stationary_box_corners':total,'largest_fraction_of_contraction_bound':mp.nstr(largest,12)}

def optimizer_search():
    # Full log-coordinate optimization, no two-class ansatz.
    rng=np.random.default_rng(382)
    rows=[]
    for q,w,eta,D in [(3,6,1.,80),(3,6,1/3,240),(5,20,1.,300)]:
        t=w**(1/D); p=D/(D-1)
        B=np.ones((q+1,q+1)); B[0,:]=t; B[:,0]=t; B[0,0]=t*t
        for i in range(1,q+1): B[i,i]=1-eta
        def f(v):
            r=np.exp(np.r_[0.,v[:q]]); c=np.exp(np.r_[0.,v[q:]])
            N=r@B@c; A=np.sum(r**p); C=np.sum(c**p)
            value=D*np.log(N)-(D-1)*(np.log(A)+np.log(C))
            grad=D*np.r_[(r*(B@c)/N-r**p/A)[1:],(c*(B@r)/N-c**p/C)[1:]]
            return -value,-grad
        found=[]
        for _ in range(40):
            start=rng.uniform(-25,0,size=2*q)
            opt=minimize(f,start,jac=True,method='L-BFGS-B',bounds=[(-100,5)]*(2*q),options={'ftol':1e-13,'gtol':1e-10,'maxiter':1000})
            found.append(-opt.fun)
        a=q//2
        lower=np.log((w+a)*(w+q-a))
        # Leakage can give a positive correction; use a diagnostic tolerance.
        assert max(found)>=lower-1e-7
        assert max(found)<lower+0.01
        rows.append({'q':q,'w':w,'eta':eta,'D':D,'starts':40,'best_found':max(found),'balanced_support_lower_bound':lower})
    return rows

if __name__=='__main__':
    rows=[]
    for q,w,eta,D in [(3,6,mp.mpf(1),80),(3,6,mp.mpf(1)/3,240),(5,20,mp.mpf(1),300)]:
        for a in [0,q//2]: rows.append(hessian_case(q,w,eta,D,a))
    for q,k,odd in [(3,2,False),(3,2,True),(5,2,False),(5,2,True)]:
        M=q**k; w=M-q; eta=mp.mpf(1)/q if odd else mp.mpf(1)
        L=M/eta; D=1+int(mp.ceil(512*L*mp.log(64*L)))
        for a in [0,q//2]: rows.append(hessian_case(q,w,eta,D,a,True))
    result={'matrix_hessian_cases':rows,'constants':random_constants(),'box_corners':adversarial_boxes(),'unrestricted_optimizer':optimizer_search(),
            'limitations':['Randomized starts and finite parameter grids do not prove a global theorem.',
                          'High-degree leakage may be below working decimal precision in objective differences; analytic gap bounds are required.',
                          'This audit is a separate program, not independent human peer review.']}
    Path('audit_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    out='PASS: audit.py\n14 direct matrix Hessian cases; 6 compared against numerical second derivatives.\n200 nonintegral parameter checks; 1280 off-stationary box corners; 120 unrestricted optimization starts.\nNo unresolved failure in the tested assertions. Universal claims rest on PAPER.tex.\n'
    Path('audit_checks.txt').write_text(out)
    print(out)
