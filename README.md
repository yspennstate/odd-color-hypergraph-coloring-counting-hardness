# A logarithmic degree loss removes color parity in hypergraph-coloring counting hardness

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

This repository contains the LaTeX source, vector figures, compiled PDF, and reproducible verification suites for *A logarithmic degree loss removes color parity in hypergraph-coloring counting hardness*.

For every fixed integer $q \ge 3$ (even or odd) and uniformity $K \ge 4$, set $k = \lfloor K/2 \rfloor$, $L = q^k$ for even $K$ and $L = q^{k + 1}$ for odd $K$, and $D = 1 + \lceil 512 L \log(64 L) \rceil$. We prove that approximating the number $Z_q(H)$ of proper $q$-colorings of $K$-uniform hypergraphs of maximum degree at most $D$ within a factor $2^{c |V(H)|}$ is NP-hard (ruling out an FPRAS unless $\mathrm{NP} = \mathrm{RP}$), giving threshold $D = q^{(1/2 + o(1)) K}$ for every fixed $q \ge 3$ without any color-parity restriction and answering the exponent-loss question in NII Shonan Report No.~186.

## Repository contents

- `main.tex` / `main.pdf`: Manuscript source and compiled PDF.
- `figures/`: Clean pure-vector PDF figures (`fig1_odd_q_phase_localization.pdf`, `fig2_degree_threshold_exponent.pdf`, `fig3_hessian_and_audit_summary.pdf`).
- `explore.py`: Symbolic covariance identity check, 638-case parameter grid, 23 small exact enumerations, 90 exact single-edge checks, and 32 full phase-map checks.
- `audit.py`: Independent Hessian and derivative checks (14 direct matrix-Hessian cases, 200 real-parameter cases, 1,280 off-stationary box corners, 120 unrestricted optimization starts).
- `independent_audit.py`: Clean-room independent suite adding a 576-case constant grid, 5 exact $C_4$ reductions, and 1,068 optimization starts across norm, full edge-simplex, pure-simplex, and paired-spin formulations.
- `make_figures.py`: Executes all three verification scripts and regenerates all three pure-vector PDF figures.

## Reproducibility

```bash
python3 make_figures.py
pdflatex main.tex && pdflatex main.tex
```

## License

Academic preprint and companion verification code.
