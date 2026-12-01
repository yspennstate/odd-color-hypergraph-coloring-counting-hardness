#!/usr/bin/env python3
"""Reproducible checks for hypergraph-coloring-hardness. Numerical checks supplement the proofs.
Run: python3 explore.py. Writes checks.json, checks.txt.
"""
import itertools as it
import json
from fractions import Fraction
from pathlib import Path
import mpmath as mp
import numpy as np
import sympy as sp

mp.mp.dps = 100
report = {}

def parameters(q, k, odd):
    M = q**k
    w = M-q
    eta = mp.mpf(1)/q if odd else mp.mpf(1)
    L = M/eta
    d = int(mp.ceil(512*L*mp.log(64*L)))
    eps = mp.exp(-d/(16*L))
    return M, w, eta, L, d, eps

def constants():
    n = 0
    largest = mp.mpf(0)
    for q in range(3, 32):
        for k in range(2, 13):
            for odd in [False, True]:
                M,w,eta,L,d,eps = parameters(q,k,odd)
                h,delta = mp.mpf(1)/(16*M),eps/w
                E = 6*d*eta*q*eps/w**2
                gamma = 4*d*eta*mp.sqrt(eps)/w
                assert w >= 2*q and w >= 6 and d >= 3
                assert 512*L*mp.log(64*L) <= d <= 2**16*L**2
                assert d*eta >= w
                assert eps <= (64*L)**(-32)*(1+mp.mpf('1e-90'))
                assert d*d*eps <= 1/(256*L**2)
                assert (1-mp.mpf('1.5')/d)**d >= mp.mpf(1)/8
                assert (1-d*eta*delta)/M >= h
                assert delta < h
                assert q*eps/w**2 < mp.mpf('0.5')
                assert E < 1/(2*mp.mpf(M)**2)
                assert gamma < mp.mpf('0.5')
                # Gap to the next unbalanced integer partition.
                a=q//2
                P=(w+a)*(w+q-a)
                Pnext=(w+a-1)*(w+q-a+1)
                gap=mp.log(mp.mpf(P)/Pnext)
                assert gap >= 1/mp.mpf(M)**2
                largest=max(largest,2*M*M*E)
                n+=1
    return {'parameter_cases':n, 'max_error_fraction_of_half_gap_bound':mp.nstr(largest,12)}

def F(y,w,eta,d):
    a=[mp.exp(d*mp.log1p(-eta*v)) for v in y]
    W=w+sum(a)
    return [v/W for v in a]

def jac(y,w,eta,d):
    f=F(y,w,eta,d)
    return mp.matrix([[d*eta*f[i]*(f[j]-(1 if i==j else 0))/(1-eta*y[j])
                       for j in range(len(y))] for i in range(len(y))])

def value(x,y,w,eta,d):
    Wx=w+sum(mp.exp(d*mp.log1p(-eta*v)) for v in x)
    Wy=w+sum(mp.exp(d*mp.log1p(-eta*v)) for v in y)
    s=sum(a*b for a,b in zip(x,y))
    return mp.log(Wx)+mp.log(Wy)-(d-1)*mp.log1p(-eta*s)

def direct_phi(x,y,w,eta,d):
    D=d+1
    p=mp.mpf(D)/d
    t=mp.power(w,mp.mpf(1)/D)
    r=[(1-sum(x))/t]+list(x)
    c=[(1-sum(y))/t]+list(y)
    B=mp.matrix([[t*t if i==j==0 else t if min(i,j)==0 else
                  1-eta if i==j else 1 for j in range(len(r))] for i in range(len(r))])
    numer=(mp.matrix(r).T*B*mp.matrix(c))[0]
    ans=D*mp.log(numer)-d*mp.log(sum(v**p for v in r))-d*mp.log(sum(v**p for v in c))
    return ans

def phase_checks():
    rows=[]
    cases=0
    for q,k,odd in [(3,2,False),(3,2,True),(5,2,False),(5,2,True),(7,2,False),(3,3,False)]:
        M,w,eta,L,d,eps=parameters(q,k,odd)
        for a in range(q+1):
            # x high on a colors, y high on the complement.
            x=[mp.mpf(1)/(w+a) if i<a else eps/(2*w) for i in range(q)]
            y=[eps/(2*w) if i<a else mp.mpf(1)/(w+q-a) for i in range(q)]
            for _ in range(8):
                x,y=F(y,w,eta,d),F(x,w,eta,d)
            xn,yn=F(y,w,eta,d),F(x,w,eta,d)
            assert max(abs(u-v) for u,v in zip(x+y,xn+yn)) < mp.mpf('1e-90')
            h=mp.mpf(1)/(16*M)
            delta=eps/w
            assert all(h<=x[i]<=mp.mpf(1)/w and y[i]<=delta for i in range(a))
            assert all(h<=y[i]<=mp.mpf(1)/w and x[i]<=delta for i in range(a,q))
            phi=value(x,y,w,eta,d)
            ideal=mp.log((w+a)*(w+q-a))
            E=6*d*eta*q*eps/w**2
            # Precision floor is explicitly recorded; no tiny-error inference from cancellation.
            assert abs(phi-ideal) <= E+mp.mpf('1e-90')
            assert abs(direct_phi(x,y,w,eta,d)-phi) < mp.mpf('1e-88')
            # Check the complete 2q by 2q derivative, with the proof's weights.
            Jx,Jy=jac(x,w,eta,d),jac(y,w,eta,d)
            zero=mp.zeros(q)
            J=mp.matrix(2*q)
            for i in range(q):
                for j in range(q):
                    J[i,q+j]=Jy[i,j]
                    J[q+i,j]=Jx[i,j]
            weights=[1 if i<a else mp.sqrt(eps) for i in range(q)]+[mp.sqrt(eps) if i<a else 1 for i in range(q)]
            norm=max(sum(abs(J[i,j])*weights[j]/weights[i] for j in range(2*q)) for i in range(2*q))
            bound=4*d*eta*mp.sqrt(eps)/w
            assert norm<=bound and norm<mp.mpf('0.5')
            if a in [0,q//2]:
                rows.append({'q':q,'K':2*k+int(odd),'d':d,'a':a,'support_product':(w+a)*(w+q-a),
                             'phi':mp.nstr(phi,18),'log10_epsilon':mp.nstr(mp.log10(eps),12),
                             'weighted_jacobian_norm':mp.nstr(norm,8)})
            cases+=1
    return {'split_cases':cases,'working_decimal_digits':mp.mp.dps,'rows':rows}

def exact_hyper_count(q,k,edges,n,odd):
    hedges=[tuple(range(k*u,k*(u+1)))+tuple(range(k*v,k*(v+1)))+((k*n+j,) if odd else ())
            for j,(u,v) in enumerate(edges)]
    return sum(all(len({c[v] for v in e})>1 for e in hedges)
               for c in it.product(range(q),repeat=k*n+int(odd)*len(edges)))

def exact_spin_count(q,k,edges,n,odd):
    w=q**k-q
    total=0
    for c in it.product(range(q+1),repeat=n):
        weight=w**c.count(0)
        for u,v in edges:
            same=c[u]==c[v] and c[u]!=0
            weight*= (q-int(same)) if odd else int(not same)
        total+=weight
    return total

def enumeration():
    cases=[]
    graphs=[(2,[(0,1)]),(3,[(0,1),(1,2)]),(3,[(0,1),(1,2),(2,0)])]
    for q,k in [(3,2),(4,2),(5,2),(3,3)]:
        for n,edges in graphs:
            for odd in [False,True]:
                assignments=q**(k*n+int(odd)*len(edges))
                if assignments>600000:
                    continue
                h=exact_hyper_count(q,k,edges,n,odd)
                z=exact_spin_count(q,k,edges,n,odd)
                assert h==z
                cases.append({'q':q,'K':2*k+int(odd),'vertices':k*n+int(odd)*len(edges),
                              'edges':len(edges),'assignments_enumerated':assignments,'colorings':h})
    return cases

def symbolic():
    x,y,s,e=sp.symbols('x y s e')
    T=1-x-y+(1-e)*s+e*x*y
    assert sp.expand((1-e)*(1-e*s)-(1-e*x)*(1-e*y)+e*T)==0
    q,t,e=sp.symbols('q t e')
    reduced=sp.Matrix([[t*t,t*q],[t,q-e]])
    assert sp.factor(reduced.det())==-e*t*t
    # Exact reduction for one edge: q^K-q, independently of spin aggregation.
    for qq in range(3,12):
        for k in range(2,7):
            w=qq**k-qq
            hard=(w+qq)**2-qq
            soft=qq*(w+qq)**2-qq
            assert hard==qq**(2*k)-qq
            assert soft==qq**(2*k+1)-qq
    return {'soft_covariance_identity':True,'antiferromagnetic_determinant':True,
            'single_edge_formulas':90}

def boundary_counterexample():
    # At finite degree, the exact support point cannot maximize the full norm.
    q,w,eta,d=3,6,mp.mpf(1),9
    D=d+1
    p=mp.mpf(D)/d
    t=mp.power(w,mp.mpf(1)/D)
    # S={1}, T={2,3}, rank-one optimal vectors on these supports.
    r=[t**d,mp.mpf(1),mp.mpf(0),mp.mpf(0)]
    c=[t**d,mp.mpf(0),mp.mpf(1),mp.mpf(1)]
    B=mp.matrix([[t*t,t,t,t],[t,0,1,1],[t,1,0,1],[t,1,1,0]])
    def objective(rr):
        z=(mp.matrix(rr).T*B*mp.matrix(c))[0]
        return D*mp.log(z)-d*mp.log(sum(v**p for v in rr))-d*mp.log(sum(v**p for v in c))
    base=objective(r)
    rr=r[:]
    rr[2]=mp.mpf('1e-30')
    gain=objective(rr)-base
    assert base==mp.log(56) or abs(base-mp.log(56))<mp.mpf('1e-95')
    assert gain>0
    return {'q':q,'w':w,'D':D,'perturbation':'1e-30','gain':mp.nstr(gain,16)}

if __name__=='__main__':
    report['constants']=constants()
    report['symbolic']=symbolic()
    report['enumeration']=enumeration()
    report['phases']=phase_checks()
    report['boundary_counterexample']=boundary_counterexample()
    Path('checks.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['PASS: all assertions in explore.py',
           'Constants: '+str(report['constants']['parameter_cases'])+' parameter cases.',
           'Exact enumerations: '+str(len(report['enumeration']))+' instances.',
           'Full phase-map checks: '+str(report['phases']['split_cases'])+' split cases.',
           'Symbolic covariance identity and reduced matrix determinant: exact.',
           'Boundary-support strengthening: explicit positive perturbation found.',
           'Finite tests supplement the analytic proof; they do not certify it for all parameters.']
    Path('checks.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
