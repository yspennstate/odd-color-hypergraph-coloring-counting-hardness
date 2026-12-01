#!/usr/bin/env python3
"""Run all three verification suites and generate three clean vector PDFs.

All plotted values come from the actual interaction/norm functionals, integer
partition products, exact reduction counts, or recorded executed checks.
Zero raster images; embedded TrueType fonts (PDF fonttype 42).
"""
from pathlib import Path
import importlib.util
import json
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
mp.mp.dps = 110
plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'DejaVu Sans',
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .7, 'lines.linewidth': 1.5,
    'savefig.transparent': False,
})
COLORS = ['#14648b', '#c15b26', '#674c91']


def save(fig, name):
    fig.savefig(OUT / name, metadata={
        'Title': name.removesuffix('.pdf'),
        'Author': 'Yitzchak Shmalo',
        'Creator': 'make_figures.py / Matplotlib',
        'CreationDate': None, 'ModDate': None,
    })
    plt.close(fig)


def exact_pair_value(q, D, B, v):
    d = D - 1
    p = mp.mpf(D) / d
    r = mp.matrix([1] + [mp.exp(z) for z in v[:q]])
    c = mp.matrix([1] + [mp.exp(z) for z in v[q:]])
    return 2 * (D * mp.log((r.T * B * c)[0])
                - d * mp.log(sum(z ** p for z in r))
                - d * mp.log(sum(z ** p for z in c)))


def replica_information(probabilities, rho):
    v = [x for x in probabilities if x > 0]
    if rho == 0:
        return mp.mpf(0)
    if rho == 1:
        return -sum(x * mp.log(x) for x in v)
    diagonal = sum(x * ((1 - rho) * x + rho) * mp.log(((1 - rho) * x + rho) / x) for x in v)
    off_diagonal = (1 - rho) * (1 - sum(x * x for x in v)) * mp.log1p(-rho)
    return diagonal + off_diagonal


def validate_overlap_identity(P, alpha, beta, B, D, phi):
    n = B.rows
    rho = mp.mpf(1) / 3
    vals = []
    rows = [mp.mpf(0)] * (n * n)
    cols = [mp.mpf(0)] * (n * n)
    energy = mp.mpf(0)
    for i in range(n):
        for j in range(n):
            for k in range(n):
                for ell in range(n):
                    u = (1 - rho) * P[i, j] * P[k, ell] + rho * int(i == k and j == ell) * P[i, j]
                    if not u:
                        continue
                    vals.append(u)
                    rows[i * n + k] += u
                    cols[j * n + ell] += u
                    energy += u * mp.log(B[i, j] * B[k, ell])
    entropy = lambda v: -sum(z * mp.log(z) for z in v if z)
    direct = D * entropy(vals) - (D - 1) * (entropy(rows) + entropy(cols)) + D * energy - 2 * phi
    identity = (-D * replica_information(list(P), rho)
                + (D - 1) * (replica_information(alpha, rho) + replica_information(beta, rho)))
    assert abs(sum(vals) - 1) < mp.mpf('1e-95')
    assert abs(direct - identity) < mp.mpf('1e-90')


def degree(q, K):
    K = int(K)
    L = q ** ((K + 1) // 2)
    digits = len(str(L)) + 40
    with mp.workdps(digits):
        d = int(mp.ceil(512 * L * mp.log(64 * L)))
    with mp.workdps(digits + 30):
        assert d == int(mp.ceil(512 * L * mp.log(64 * L)))
        D = d + 1
        exponent = float(mp.log(D) / mp.log(q) / K)
        ratio = float(mp.mpf(D) / mp.power(q, mp.mpf(K) / 2))
    return D, exponent, ratio


def main():
    subprocess.run([sys.executable, str(ROOT / 'explore.py')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'audit.py')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'independent_audit.py')], cwd=ROOT, check=True)

    spec = importlib.util.spec_from_file_location('replayed_independent_audit', ROOT / 'independent_audit.py')
    ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    checks = json.loads((ROOT / 'checks.json').read_text(encoding='utf-8'))
    audit = json.loads((ROOT / 'audit_checks.json').read_text(encoding='utf-8'))
    independent = json.loads((ROOT / 'numerical_results.json').read_text(encoding='utf-8'))

    # Figure 1
    overlap_data = []
    fig, axes = plt.subplots(3, 2, figsize=(7.5, 8.32), gridspec_kw={'height_ratios': [1.08, 1, 1]})
    for col, q in enumerate([3, 5]):
        ax = axes[0, col]
        loc = axes[1, col]
        for ik, K in enumerate([4, 5, 6]):
            w, eta, L, D, t, B = ref.setup(q, K)
            a_star = q // 2
            Pstar = (w + a_star) * (w + q - a_star)
            vals = []
            for a in range(q + 1):
                v, P, alpha, beta, phi = ref.candidate(q, w, eta, D, t, B, a)
                val2 = exact_pair_value(q, D, B, v)
                assert abs(val2 - 2 * phi) < mp.mpf('1e-95')
                deficit = val2 - 2 * mp.log(Pstar)
                vals.append(float(deficit))
                if a == a_star:
                    r = [mp.mpf(1)] + [mp.exp(z) for z in v[:q]]
                    c = [mp.mpf(1)] + [mp.exp(z) for z in v[q:]]
                    denomr, denomc = t + sum(r[1:]), t + sum(c[1:])
                    logratios = [(v[i] - v[q + i] + mp.log(denomc / denomr)) / mp.log(10) for i in range(q)]
                    validate_overlap_identity(P, alpha, beta, B, D, phi)
                    loc.plot(range(1, q + 1), [float(z) for z in logratios],
                             marker=['o', 's', '^'][ik], color=COLORS[ik],
                             ls=['-', '--', ':'][ik], label=f'$K={K}$')
                    overlap_values = []
                    for j in range(81):
                        rho = mp.mpf(j) / 80
                        delta = (-D * replica_information(list(P), rho)
                                 + (D - 1) * (replica_information(alpha, rho) + replica_information(beta, rho)))
                        assert delta <= mp.mpf('1e-90')
                        overlap_values.append(float(delta / (D - 1)))
                        overlap_data.append({'q': q, 'K': K, 'rho': str(rho), 'Psi2_minus_2_Phi': mp.nstr(delta, 60)})
                    axes[2, col].plot(np.linspace(0, 1, 81), overlap_values,
                                      color=COLORS[ik], ls=['-', '--', ':'][ik], label=f'$K={K}$')
            ax.plot(range(q + 1), vals, marker=['o', 's', '^'][ik],
                    ls=['-', '--', ':'][ik], color=COLORS[ik],
                    label=f'$K={K}$, $w={w}$', zorder=4 - ik)
        ax.axhline(0, color='.4', lw=.7)
        ax.axvspan(q // 2 - .13, q // 2 + .13, color='#b4cfb9', alpha=.35, lw=0)
        ax.axvspan(q // 2 + 1 - .13, q // 2 + 1 + .13, color='#b4cfb9', alpha=.35, lw=0)
        ax.set(xlabel='Number of colors high on the left, $a$', ylabel=r'$\Phi_2(a)-2\log P_*$')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(f'{chr(65 + col)}  $q={q}$: partition values', pad=27)
        ax.legend(loc='lower center', frameon=False)
        ax.grid(axis='y', color='.9', lw=.5)
        products = [(q * q - q + a) * (q * q - a) for a in range(q + 1)]
        ax.text(.5, 1.025, '$K=4,5$: $P_a=$ ' + ', '.join(map(str, products)),
                ha='center', transform=ax.transAxes, fontsize=8.5)
        loc.axhline(0, color='.4', lw=.7)
        loc.set(title=f'{chr(67 + col)}  Dominant {q // 2}+{q // 2 + 1} phase: all colors',
                xlabel='Color label $i$', ylabel=r'$\log_{10}(x_i/y_i)$')
        loc.set_xticks(range(1, q + 1)); loc.grid(axis='y', color='.9', lw=.5)
        loc.legend(loc='upper right', frameon=False)
        ov = axes[2, col]
        ov.set(title=f'{chr(69 + col)}  Correlated overlap: exact functional',
               xlabel=r'Replica coupling $\rho$', ylabel=r'$[\Psi_2(U_\rho)-2\Phi_*]/d$')
        ov.axhline(0, color='.4', lw=.7); ov.grid(axis='y', color='.9', lw=.5)
        ov.legend(frameon=False, loc='lower left')
        endpoint_rows = [r for r in overlap_data if r['q'] == q and r['rho'] == '1.0']
        endpoint_values = ', '.join(f"{float(r['Psi2_minus_2_Phi']):.3f}" for r in endpoint_rows)
        ov.text(.28, .68, '$\\rho=1$: unscaled gaps\n' + endpoint_values,
                transform=ov.transAxes, va='top', fontsize=8)
    fig.subplots_adjust(left=.10, right=.98, top=.93, bottom=.075, wspace=.33, hspace=.65)
    fig.text(.5, .012, r'Independent-overlap slice: $\Phi_2=2\Phi$. Positive leakage is retained; '
             'dominant corrections lie below plotting resolution.', ha='center', fontsize=8)
    save(fig, 'fig1_odd_q_phase_localization.pdf')

    # Figure 2
    Ks = sorted(set(range(4, 257)) | set(np.geomspace(258, 2048, 130).astype(int)))
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.5), gridspec_kw={'height_ratios': [1.1, 1]})
    for iq, q in enumerate([3, 5, 7]):
        qq = []
        for K in Ks:
            D, exponent, ratio = degree(q, K)
            qq.append({'K': int(K), 'log_q_Delta_over_K': exponent, 'Delta_over_q_half_K': ratio})
        for parity, style in [(0, '-'), (1, '--')]:
            rows = [r for r in qq if r['K'] % 2 == parity]
            axes[0].plot([r['K'] for r in rows], [r['log_q_Delta_over_K'] for r in rows],
                         color=COLORS[iq], ls=style,
                         label=f'$q={q}$' + (' (even $K$)' if not parity else ' (odd $K$)'))
            rows = [r for r in rows if r['K'] <= 256]
            axes[1].plot([r['K'] for r in rows], [r['Delta_over_q_half_K'] for r in rows],
                         color=COLORS[iq], ls=style)
    axes[0].axhline(.5, color='#303030', lw=1, ls=':')
    axes[0].set(xscale='log', xlim=(4, 2048), ylim=(.48, 2.45),
                xlabel='Uniformity $K$ (log scale)', ylabel=r'$\log_q\!\Delta(q,K)\,/\,K$',
                title=r'A  Explicit bound approaches the Shonan exponent $1/2$')
    axes[0].legend(ncol=3, frameon=False, loc='upper right', columnspacing=1)
    axes[0].text(11, .61, r'$1/2+O_q(\log K/K)$', fontsize=9)
    axes[1].set(yscale='log', xlim=(4, 256), ylim=(.65, 2e6),
                xlabel='Uniformity $K$', ylabel=r'$\Delta(q,K)\,/\,q^{K/2}$',
                title='B  The degree ratio grows: a constant-factor bound remains open')
    axes[1].axhline(1, color='.35', ls=':', lw=1)
    axes[1].text(12, 1.6, r'Unit $q^{K/2}$ reference; no hardness constant asserted', fontsize=8, va='bottom')
    axes[1].text(12, 25, '$O(q^{K/2})$ would require a bounded ratio.\nThe present bound has a logarithmic loss in $L$.', fontsize=9)
    for ax in axes:
        ax.grid(axis='y', color='.9', lw=.5)
    fig.subplots_adjust(left=.12, right=.98, top=.94, bottom=.09, hspace=.43)
    save(fig, 'fig2_degree_threshold_exponent.pdf')

    # Figure 3
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.5), gridspec_kw={'height_ratios': [1, 1.16]})
    ax, edge, counts, reduction = axes.ravel()
    for ic, row in enumerate(independent['cases']):
        values = np.array(list(map(float, row['hessian']['norm_diagonally_scaled_eigenvalues'])))
        ax.plot([ic, ic], [min(values), max(values)], color=COLORS[ic % 3], lw=2)
        ax.scatter(np.full(len(values), ic), values, color=COLORS[ic % 3], s=16, zorder=3)
        psi = list(map(float, row['hessian']['Psi_Fisher_scaled_eigenvalues']))
        ax.scatter([ic], [max(psi)], marker='x', color='black', s=32, zorder=4)
        eig = np.array(row['hessian']['edge_Fisher_scaled_eigenvalues'])
        edge.scatter(np.full(len(eig), ic), -eig, color=COLORS[ic % 3], s=10)
    labels = [f"({r['q']},{r['K']})" for r in independent['cases']]
    ax.axhline(0, color='.35', lw=.8, ls=':')
    ax.set(xticks=range(5), xticklabels=labels, ylim=(-1.12, .08),
           xlabel='$(q,K)$', ylabel='Eigenvalue', title='A  Norm and phase Hessian spectra')
    ax.text(.04, .79, 'Dots: diagonal congruence of norm Hessian\n'
            r'$\times$: Fisher marginal Hessian of $\Psi$ (rounds to $-1$)',
            transform=ax.transAxes, fontsize=8, va='top')
    edge.set(xticks=range(5), xticklabels=labels, yscale='log',
             xlabel='$(q,K)$', ylabel=r'$-\lambda$ of edge Hessian (log scale)',
             title='B  Full edge-simplex Hessian spectra')
    edge.text(.05, .50, 'Fisher congruence + tangent projection\n12, 15, 12, 30, 35 tangent directions\nAll eigenvalues are strictly negative.',
              transform=edge.transAxes, fontsize=8)
    names = ['Primary constant grid', 'Real-parameter checks', 'Box corners',
             'Initial unrestricted starts', 'Separate constant grid',
             'Separate norm starts', 'Full edge-simplex starts',
             'Pure-simplex starts', 'Paired-spin starts']
    numbers = [
        checks['constants']['parameter_cases'],
        audit['constants']['nonintegral_parameter_cases'],
        audit['box_corners']['off_stationary_box_corners'],
        sum(r['starts'] for r in audit['unrestricted_optimizer']),
        independent['constant_grid']['cases'],
    ]
    numbers += [sum(r[k]['starts'] for r in independent['cases'])
                for k in ['norm_search', 'edge_search', 'pure_simplex_search', 'paired_spin_search']]
    counts.barh(np.arange(len(names)) + .2, numbers, color=['#14648b'] * 4 + ['#674c91'] * 5, height=.34)
    counts.set_yticks([]); counts.invert_yaxis()
    counts.set(xlim=(0, 1500), ylim=(8.7, -.7), xlabel='Executed cases / starts (separate runs)',
               title='C  Replayed verification counts')
    for i, n in enumerate(numbers):
        counts.text(0, i - .12, names[i], va='bottom', fontsize=8.5)
        counts.text(n + 20, i + .2, f'{n:,}', va='center', fontsize=8.5)
    counts.spines['left'].set_visible(False); counts.tick_params(axis='y', length=0)
    reduction.axis('off'); reduction.set_title('D  Exact odd-arity reduction', loc='left')
    text = ('$K=2k+1$, one private vertex per edge\n\n'
            '$|e_H|=K$ distinct vertices; distinct edges\n'
            'Block degree $D$; private degree $1$\n'
            '$|V(H)|=(k+D/2)|V(G)|$\n'
            '$Z_q(H)=q^{|E(G)|}Z_B(G)$\n\n'
            'Exact $C_4$ checks ($k=2$, test degree $2$):')
    reduction.text(0, .96, text, transform=reduction.transAxes, va='top', fontsize=9, linespacing=1.4)
    odd = [r for r in independent['reduction_checks'] if r['K'] % 2]
    table = reduction.table(cellText=[[r['q'], r['hypergraph_vertices'], f"{int(r['exact_colorings']):,}"] for r in odd],
                            colLabels=['$q$', '$|V(H)|$', 'Exact colorings'],
                            colWidths=[.15, .25, .60], bbox=[0, .035, 1, .23], cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(8)
    for cell in table.get_celld().values():
        cell.set_linewidth(.4); cell.set_edgecolor('.65')
    fig.subplots_adjust(left=.10, right=.98, top=.95, bottom=.08, wspace=.38, hspace=.51)
    save(fig, 'fig3_hessian_and_audit_summary.pdf')
    print('Generated three clean vector PDFs in', OUT)


if __name__ == '__main__':
    main()
