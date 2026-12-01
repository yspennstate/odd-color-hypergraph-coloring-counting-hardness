#!/usr/bin/env python3
"""Independent hostile numerical audit. Does not import or execute hypergraph-coloring-hardness code.

Dependencies: numpy, scipy, mpmath. Run from this directory:
    python3 independent_audit.py > independent_audit.txt
Random searches are diagnostics, never global certificates. All q+1 spins are
retained. Exact Hessian formulae are evaluated at high precision; numerical
eigenvalues are not represented as exact algebraic numbers.
"""
import hashlib
import itertools
import json
from pathlib import Path

import mpmath as mp
import numpy as np
import scipy
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.special import logsumexp

mp.mp.dps = 110
SEED = 382097920261201
RNG = np.random.default_rng(SEED)
CASES = [(3, 4), (3, 5), (3, 6), (5, 4), (5, 5)]


def setup(q, K):
    k = K // 2
    w = q**k - q
    eta = mp.mpf(1)/q if K % 2 else mp.mpf(1)
    L = q**((K+1)//2)
    D = 1 + int(mp.ceil(512*L*mp.log(64*L)))
    t = mp.root(w, D)
    B = mp.matrix(q+1)
    for i in range(q+1):
        for j in range(q+1):
            B[i, j] = (t*t if i == j == 0 else t if min(i, j) == 0
                       else 1-eta if i == j else 1)
    return w, eta, L, D, t, B


def log_response(v, B, d):
    """Original matrix response in 2q unconstrained log ratios, r0=c0=1."""
    q = B.rows-1
    r = mp.matrix([1]+[mp.exp(z) for z in v[:q]])
    c = mp.matrix([1]+[mp.exp(z) for z in v[q:]])
    br, bc = B*r, B*c
    return [d*mp.log(bc[i]/bc[0]) for i in range(1, q+1)] + [
        d*mp.log(br[i]/br[0]) for i in range(1, q+1)]


def candidate(q, w, eta, D, t, B, a):
    # This seed selects a partition; no equality constraints are imposed in iteration.
    d = D-1
    hi = -d*mp.log(t)
    lo = hi-d*eta/w
    v = [hi if i < a else lo for i in range(q)] + [
        lo if i < a else hi for i in range(q)]
    for iteration in range(60):
        nv = log_response(v, B, d)
        if max(abs(x-y) for x, y in zip(v, nv)) < mp.mpf('1e-95'):
            v = nv
            break
        v = nv
    else:
        raise AssertionError('candidate did not converge')
    r = mp.matrix([1]+[mp.exp(z) for z in v[:q]])
    c = mp.matrix([1]+[mp.exp(z) for z in v[q:]])
    z = (r.T*B*c)[0]
    P = mp.matrix(q+1)
    for i in range(q+1):
        for j in range(q+1):
            P[i, j] = r[i]*B[i, j]*c[j]/z
    alpha = [sum(P[i, j] for j in range(q+1)) for i in range(q+1)]
    beta = [sum(P[i, j] for i in range(q+1)) for j in range(q+1)]
    p = mp.mpf(D)/d
    norm_alpha = [ri**p/sum(rj**p for rj in r) for ri in r]
    assert max(abs(x-y) for x, y in zip(alpha, norm_alpha)) < mp.mpf('1e-90')
    value = D*mp.log(z)-d*mp.log(sum(ri**p for ri in r))-d*mp.log(sum(ci**p for ci in c))
    return v, P, alpha, beta, value


def stable_norm(v, q, w, eta, D):
    """Original norm objective, evaluated without cancellation of O(D) terms.

    x0=t*r0/(t*r0+sum r), xi=ri/(t*r0+sum r).
    Sum r_i^p = 1 + sum xi*expm1(log(xi)/d), with mixed weight.
    """
    d = D-1
    logt = np.log(w)/D
    xx = np.exp(np.r_[logt, v[:q]] - logsumexp(np.r_[logt, v[:q]]))
    yy = np.exp(np.r_[logt, v[q:]] - logsumexp(np.r_[logt, v[q:]]))
    def normlog(x):
        lx = np.log(np.maximum(x, 1e-300))
        lx[0] -= np.log(w)
        return np.log1p(np.sum(x*np.expm1(lx/d)))
    return D*np.log1p(-eta*np.dot(xx[1:], yy[1:])) - d*(normlog(xx)+normlog(yy))


def norm_search(q, w, eta, D, B, expected):
    """No block ansatz: all 2q independent log-message coordinates vary."""
    d = D-1
    bb = np.array(B.tolist(), dtype=float)
    logB = np.full(bb.shape, -np.inf)
    np.log(bb, out=logB, where=bb > 0)
    def fun(v):
        lr, lc = np.r_[0., v[:q]], np.r_[0., v[q:]]
        lbc = logsumexp(logB+lc[None, :], axis=1)
        lbr = logsumexp(logB+lr[None, :], axis=1)
        lz = logsumexp(lr+lbc)
        p = D/d
        ar = np.exp(lr+lbc-lz); nr = np.exp(p*lr-logsumexp(p*lr))
        ac = np.exp(lc+lbr-lz); nc = np.exp(p*lc-logsumexp(p*lc))
        grad = D*np.r_[(ar-nr)[1:], (ac-nc)[1:]]
        return -stable_norm(v, q, w, eta, D), -grad
    starts = []
    for _ in range(48):
        # Independent coordinates, including 3-block and near-symmetric starts.
        starts.append(RNG.uniform(-12, 2, size=2*q))
    for _ in range(32):
        starts.append(RNG.uniform(-d*eta/w, 1, size=2*q))
    for _ in range(16):
        starts.append(RNG.normal(-np.log(w), .005, size=2*q))
    vals, successes = [], 0
    for v in starts:
        result = minimize(fun, v, jac=True, method='L-BFGS-B',
                          bounds=[(-2*d*eta/w-30, 12)]*(2*q),
                          options={'maxiter':1500, 'ftol':1e-14, 'gtol':1e-9})
        vals.append(-float(result.fun))
        successes += int(result.success)
    assert np.all(np.isfinite(vals))
    return {'dimension':2*q, 'starts':len(vals), 'optimizer_successes':successes,
            'best':max(vals), 'worst':min(vals),
            'best_minus_candidate':max(vals)-expected,
            'above_candidate_1e_7':sum(x > expected+1e-7 for x in vals)}


def edge_search(q, w, eta, D, B, expected, pure_only=False):
    """Optimize F(P) on every allowed edge-simplex coordinate (no rank ansatz).

    F(P)=D H(P)-d H(rows)-d H(columns)+D<P,log B>.
    For pure_only, searches the requested q^2-1 simplex as a face of the
    complete (q+1)-spin model; forbidden diagonal coordinates are fixed zero.
    """
    size = q+1
    bb = np.array(B.tolist(), float)
    allowed = bb > 0
    if pure_only:
        allowed[0, :] = False
        allowed[:, 0] = False
    ii, jj = np.where(allowed)
    logb = np.log(bb[ii, jj])
    def fun(v):
        logits = np.r_[0., v]
        lp = logits-logsumexp(logits)
        p = np.exp(lp)
        alpha = np.bincount(ii, weights=p, minlength=size)
        beta = np.bincount(jj, weights=p, minlength=size)
        la = np.log(np.maximum(alpha[ii], 1e-300))
        lb = np.log(np.maximum(beta[jj], 1e-300))
        # Algebraically stable mutual-information form, not entropy subtraction.
        Hs = -np.dot(p, la+lb)
        val = Hs-D*np.dot(p, lp-la-lb-logb)
        g = D*(-lp+logb)+(D-1)*(la+lb)
        grad = p*(g-np.dot(p, g))
        return -val, -grad[1:]
    starts = [RNG.normal(0, scale, len(ii)-1) for scale in [1, 4, 12] for _ in range(12)]
    # Arbitrary full-dimensional perturbations of every partition support.
    for a in range(q+1):
        r = np.r_[w, [1 if i < a else 1e-15 for i in range(q)]]
        c = np.r_[w, [1e-15 if i < a else 1 for i in range(q)]]
        pp = r[ii]*bb[ii, jj]*c[jj]
        lp = np.log(pp)
        starts.append(lp[1:]-lp[0]+RNG.normal(0, .1, len(ii)-1))
    vals, successes = [], 0
    for v in starts:
        result = minimize(fun, v, jac=True, method='L-BFGS-B',
                          bounds=[(-85, 85)]*len(v),
                          options={'maxiter':1800, 'ftol':1e-14, 'gtol':1e-8})
        vals.append(-float(result.fun))
        successes += int(result.success)
    assert np.all(np.isfinite(vals))
    return {'ambient_simplex_dimension':(q*q-1 if pure_only else size*size-1),
            'allowed_face_dimension':len(ii)-1, 'pure_only':pure_only,
            'starts':len(vals), 'optimizer_successes':successes,
            'best':max(vals), 'best_minus_full_candidate':max(vals)-expected,
            'above_candidate_1e_7':sum(x > expected+1e-7 for x in vals),
            'logit_bounds':[-85, 85],
            'limitation':'finite precision cannot represent theorem-degree leakage; direct search can stall'}


def hessian(q, w, eta, D, t, B, v, P, alpha, beta):
    """Independently form exact Fisher-scaled Hessian of F on edge simplex.

    For dP_e=sqrt(P_e)*u_e, the quadratic form is
    u^T[-D I+d(R^T R+C^T C)]u, with sum sqrt(P_e)u_e=0.
    Report its numerical eigenvalues and those of the log-norm Hessian after
    a positive diagonal congruence. Congruences preserve inertia, not values.
    """
    d = D-1
    entries = [(i, j) for i in range(q+1) for j in range(q+1) if B[i,j] > 0]
    n = len(entries)
    # Work in double only after forming bounded, scaled high-precision entries.
    H = mp.matrix(n)
    for e, (i,j) in enumerate(entries):
        for f, (k,l) in enumerate(entries):
            entry_value = -D*int(e==f)
            if i == k:
                entry_value += d*mp.sqrt(P[i,j]*P[k,l])/alpha[i]
            if j == l:
                entry_value += d*mp.sqrt(P[i,j]*P[k,l])/beta[j]
            H[e,f] = entry_value
    root = np.array([float(mp.sqrt(P[i,j])) for i,j in entries])
    Q = null_space(root[None,:])
    # einsum avoids platform BLAS warnings on extreme subnormal entries.
    hd = np.einsum('ia,ij,jb->ab', Q, np.array(H.tolist(), float), Q)
    ev = np.linalg.eigvalsh(hd)
    r = mp.matrix([1]+[mp.exp(z) for z in v[:q]])
    c = mp.matrix([1]+[mp.exp(z) for z in v[q:]])
    x = [t*r[0]]+[r[i] for i in range(1,q+1)]
    y = [t*c[0]]+[c[i] for i in range(1,q+1)]
    x = [z/sum(x) for z in x]
    y = [z/sum(y) for z in y]
    s = sum(x[i]*y[i] for i in range(1,q+1))
    z = 1-eta*s
    covariance = mp.matrix(q+1)
    # Algebraically expand the covariance BEFORE evaluation: avoids subtracting
    # two O(1) probabilities to recover a 10^-2000 signal at 110 digits.
    for i in range(q+1):
        for j in range(q+1):
            yi = y[i] if i else mp.mpf(0)
            xj = x[j] if j else mp.mpf(0)
            covariance[i,j] = eta*x[i]*y[j]/z**2 * (
                yi+xj-s-int(i==j and i>0)*z-eta*yi*xj)
    N = mp.matrix(2*q)
    marg = alpha[1:]+beta[1:]
    for i in range(q):
        for j in range(q):
            N[i,j] = -mp.mpf(D)/d*(alpha[i+1]*int(i==j)-alpha[i+1]*alpha[j+1])
            N[q+i,q+j] = -mp.mpf(D)/d*(beta[i+1]*int(i==j)-beta[i+1]*beta[j+1])
            N[i,q+j] = N[q+j,i] = D*covariance[i+1,j+1]
    for i in range(2*q):
        for j in range(2*q):
            N[i,j] /= mp.sqrt(marg[i]*marg[j])
    ne = mp.eigsy(N, eigvals_only=True)
    # Correlation matrix after removing its unit singular pair, in high precision.
    A = mp.matrix(q+1)
    for i in range(q+1):
        for j in range(q+1):
            A[i,j] = covariance[i,j]/mp.sqrt(alpha[i]*beta[j])
    # Frobenius upper bound is robust to exponentially tiny singular values.
    rho_bound = d*mp.sqrt(sum(v*v for v in A))
    # H_Psi in Fisher marginal coordinates: d I - D (I+L)^(-1).
    # L has eigenvalues +/- sigma_i of the centered normalized covariance.
    # Rescale before SVD: every genuine entry can be below 10^-1000.
    scale = max(abs(z) for z in A)
    singular = mp.svd_r(A/scale, compute_uv=False)
    singular = [singular[i]*scale for i in range(q)]
    phase_eig = [((d*lam-1)/(1+lam)) for sig in singular for lam in [sig,-sig]]
    assert all(e < 0 for e in phase_eig)
    assert ev[-1] < -.99
    assert max(ne) < 0
    assert rho_bound < mp.mpf('1e-70')
    return {'edge_tangent_dimension':len(ev),
            'edge_Fisher_scaled_eigenvalues':[float(x) for x in ev],
            'norm_diagonally_scaled_eigenvalues':[mp.nstr(x,18) for x in ne],
            'Psi_Fisher_scaled_eigenvalues':[mp.nstr(x,18) for x in phase_eig],
            'log10_nontrivial_correlation_singular_values':[mp.nstr(mp.log10(x),16) for x in singular],
            'jacobian_spectral_radius_Frobenius_bound_numerical':mp.nstr(rho_bound,12),
            'edge_hessian_largest':float(ev[-1]),
            'interpretation':'exact Hessian formulas, numerical spectra; scales preserve inertia'}


def paired_search(q, D, B, vstar, expected):
    """Attack second moment through unconstrained paired-spin B tensor B.

    Each side varies on the entire (q+1)^2-1 probability simplex. This is
    larger than the requested q^2-1 overlap space. Relaxing the fixed-phase
    marginal constraints can only increase the second-moment optimum.
    """
    bb=np.kron(np.array(B.tolist(),float),np.array(B.tolist(),float))
    n=bb.shape[0]
    d=D-1
    deltaB=bb-1
    def fun(v):
        lr=np.r_[0.,v[:n-1]]; lc=np.r_[0.,v[n-1:]]
        lr-=logsumexp(lr);lc-=logsumexp(lc)
        r=np.exp(lr);c=np.exp(lc)
        er=np.dot(r,np.expm1(lr/d));ec=np.dot(c,np.expm1(lc/d))
        nr=1+er;nc=1+ec
        correction=np.einsum('i,ij,j',r,deltaB,c)
        z=1+correction
        value=D*np.log1p(correction)-d*(np.log1p(er)+np.log1p(ec))
        ar=r*np.einsum('ij,j->i',bb,c)/z
        ac=c*np.einsum('ij,j->i',bb,r)/z
        gr=r*np.exp(lr/d)/nr;gc=c*np.exp(lc/d)/nc
        grad=D*np.r_[(ar-gr)[1:],(ac-gc)[1:]]
        return -value,-grad
    lr=np.r_[0.,[float(z) for z in vstar[:q]]]
    lc=np.r_[0.,[float(z) for z in vstar[q:]]]
    seed=np.r_[(lr[:,None]+lr[None,:]).ravel()[1:],(lc[:,None]+lc[None,:]).ravel()[1:]]
    starts=[seed+RNG.normal(0,scale,2*(n-1)) for scale in [.3,3,15] for _ in range(6)]
    starts += [RNG.uniform(-12,2,2*(n-1)) for _ in range(18)]
    vals=[];success=0
    for start in starts:
        opt=minimize(fun,start,jac=True,method='L-BFGS-B',
                     bounds=[(min(seed)*2-50,15)]*len(start),
                     options={'maxiter':1500,'ftol':1e-13,'gtol':1e-8})
        vals.append(-float(opt.fun));success+=int(opt.success)
    assert np.all(np.isfinite(vals))
    return {'per_side_probability_simplex_dimension':n-1,
            'optimization_dimension':2*(n-1),'starts':len(vals),
            'optimizer_successes':success,'best':max(vals),
            'best_minus_twice_candidate':max(vals)-2*expected,
            'above_twice_candidate_1e_6':sum(x>2*expected+1e-6 for x in vals),
            'limitation':'unconstrained paired-spin search; fixed-phase uniqueness follows analytically from GSV Lemma 3.2'}


def constant_grid():
    rows=[]
    for q in range(3,51):
        for K in range(4,16):
            w,eta,L,D,t,B=setup(q,K)
            d=D-1;M=w+q
            logeps=-mp.mpf(d)*eta/(16*M)
            logerror=mp.log(6*d*eta*q/w**2)+logeps
            loggamma=mp.log(4*d*eta/w)+logeps/2
            assert d>=3 and d<=2**16*L**2 and d*eta>=w
            assert 2*mp.log(d)+logeps < -mp.log(256)-2*mp.log(L)
            assert logerror < -mp.log(2)-2*mp.log(M)
            assert loggamma < -mp.log(2)
            rows.append((q,K,D,float(logerror+mp.log(2)+2*mp.log(M))))
    return {'cases':len(rows),'largest_log_error_over_half_gap':max(r[3] for r in rows),
            'extra_odd_arity_degrees':{f'q={q},K=7':setup(q,7)[3] for q in [3,5]}}


def reductions():
    out=[]
    for q,K in CASES:
        k=K//2
        # C4 is simple, triangle-free, regular; degree 2 suffices to test identity.
        edges=[(0,1),(1,2),(2,3),(3,0)]
        h_edges=[]
        for e,(u,v) in enumerate(edges):
            h=tuple(range(u*k,(u+1)*k))+tuple(range(v*k,(v+1)*k))
            if K%2:
                h += (4*k+e,)
            h_edges.append(h)
        assert all(len(h)==K and len(set(h))==K for h in h_edges)
        assert len({frozenset(h) for h in h_edges})==len(edges)
        degrees={v:sum(v in h for h in h_edges) for h in h_edges for v in h}
        assert all(degrees[v]==2 for v in range(4*k))
        if K%2:
            assert all(degrees[v]==1 for v in range(4*k,4*k+4))
        # Independently enumerate all q^k block assignments, not aggregated spins.
        blocks=list(itertools.product(range(q), repeat=k))
        compat=np.empty((len(blocks),len(blocks)),dtype=object)
        for i,a in enumerate(blocks):
            for j,b in enumerate(blocks):
                mono=len(set(a+b))==1
                compat[i,j]=q-int(mono) if K%2 else int(not mono)
        c2=compat@compat
        direct=sum(c2[i,j]*c2[j,i] for i in range(len(blocks)) for j in range(len(blocks)))
        w=q**k-q
        agg=0
        for state in itertools.product(range(q+1),repeat=4):
            term=w**state.count(0)
            for u,v in edges:
                same=state[u]==state[v] and state[u]!=0
                term *= q-int(same) if K%2 else int(not same)
            agg += term
        assert direct==agg
        out.append({'q':q,'K':K,'test_graph':'C4','exact_colorings':str(direct),
                    'hypergraph_vertices':4*k+(4 if K%2 else 0),
                    'max_degree':max(degrees.values()),'simple_and_uniform':True})
    return out


if __name__=='__main__':
    print('hypergraph-coloring-hardness independent hostile audit; seed',SEED,flush=True)
    print('numpy',np.__version__,'scipy',scipy.__version__,'mpmath',mp.__version__,flush=True)
    report={'seed':SEED,'mp_decimal_digits':mp.mp.dps,'cases':[]}
    for q,K in CASES:
        w,eta,L,D,t,B=setup(q,K)
        candidates=[]
        for a in range(q+1):
            v,P,alpha,beta,value=candidate(q,w,eta,D,t,B,a)
            candidates.append((v,P,alpha,beta,value))
        a=q//2
        v,P,alpha,beta,value=candidates[a]
        expected=float(value)
        assert all(z[4] <= value+mp.mpf('1e-85') for z in candidates)
        row={'q':q,'K':K,'w':w,'eta':str(eta),'L':L,'D':D,
             'candidate_value':mp.nstr(value,24),
             'partition_values':[mp.nstr(z[4],24) for z in candidates],
             'minimum_log10_positive_P':mp.nstr(min(mp.log10(z) for z in P if z>0),14),
             'hessian':hessian(q,w,eta,D,t,B,v,P,alpha,beta),
             'norm_search':norm_search(q,w,float(eta),D,B,expected),
             'edge_search':edge_search(q,w,float(eta),D,B,expected),
             'pure_simplex_search':edge_search(q,w,float(eta),D,B,expected,True),
             'paired_spin_search':paired_search(q,D,B,v,expected)}
        report['cases'].append(row)
        print(json.dumps(row,indent=2),flush=True)
    report['reduction_checks']=reductions()
    print('EXACT REDUCTIONS',json.dumps(report['reduction_checks'],indent=2),flush=True)
    report['constant_grid']=constant_grid()
    print('CONSTANT GRID',json.dumps(report['constant_grid'],indent=2),flush=True)
    assert all(row[name]['above_candidate_1e_7']==0 for row in report['cases']
               for name in ['norm_search','edge_search','pure_simplex_search'])
    assert all(row['paired_spin_search']['above_twice_candidate_1e_6']==0 for row in report['cases'])
    Path('numerical_results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: no numerical counterexample found.',flush=True)
    print('Finite searches and scaled numerical Hessians do not certify global optimality.',flush=True)
