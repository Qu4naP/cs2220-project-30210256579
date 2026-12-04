# cs2220-project-30210256579
# CS 2220 Final Project (PRJ-12): Urban Traffic Corridor Flow Balance & Nonlinear Congestion Equilibrium

**Student:** Phan Anh Quan (Student ID: 30210256579)  
**Course:** CS 2220 — Numerical Methods in Computing (TROY-CS 2220 A)  
**Domain:** Transportation Engineering & Smart Cities

## Project Overview
This repository contains a modular Python numerical toolkit for modeling an urban traffic corridor:
- **Workstream A (`src/linear_solvers.py`):** Solves the 9-intersection and 25-intersection flow-balance system $(I - P^T)q = d$ using custom Gaussian elimination with partial pivoting, LU factorization, Jacobi, Gauss-Seidel, and SOR solvers, alongside spectral radius and condition-number diagnostics.
- **Workstream B (`src/root_finders.py`):** Solves Bureau of Public Roads (BPR) travel-time capacity thresholds and Wardrop two-route user equilibrium across five demand levels ($Q_{\text{tot}} \in \{1800, 2600, 3400, 4200, 5000\}$ veh/h) using custom Bisection, Secant, and Newton-Raphson methods.
- **Workstream C (`src/interpolation.py`):** Reconstructs a 24-hour bi-modal traffic volume profile using custom Lagrange and Newton divided-difference polynomials ($n = 6, 10, 14$) with Uniform vs. Chebyshev nodes to evaluate Runge oscillations.
- **Workstream D (`src/differentiation.py`):** Computes instantaneous arrival rate changes $dq/dt$, LWR Greenshields shockwave speeds $w = dq/dk$, a floating-point $h$-sweep ($10^{-11}$ to $10^{-1}$) on $dt_1/dv$, and 1st-/2nd-order Taylor delay approximations around $v = C_1$.

## Repository Structure
```text
cs2220-project-30210256579/
├── README.md
├── requirements.txt
├── src/
│   ├── model.py
│   ├── linear_solvers.py
│   ├── root_finders.py
│   ├── interpolation.py
│   └── differentiation.py
├── notebooks/
│   └── main_analysis.ipynb
├── data/          # Generated Pandas CSV summary tables
├── figures/       # 6 Matplotlib PNGs (300 DPI) + 1 Bokeh interactive HTML
└── report/        # Final 15-20 page Word report (.docx)
```

## Setup & Reproduction
```bash
git clone [https://github.com/Qu4naP/cs2220-project-30210256579.git](https://github.com/Qu4naP/cs2220-project-30210256579.git)
cd cs2220-project-30210256579
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/main_analysis.ipynb --inplace
```

Open `figures/bokeh_wardrop_dashboard.html` in any web browser to interact with the corridor demand and Wardrop route-split simulator.

## Key Numerical Findings
- **Flow Balance & Conditioning:** Total corridor inflow matches total exit flow to within $1.82 \times 10^{-12}$ veh/h (9-node) and $0.00$ veh/h (25-node). On the 25-intersection district, SOR ($\omega = 1.15$) converges in 24 iterations vs. 35 for Gauss-Seidel and 66 for Jacobi.
- **Wardrop Equilibrium:** At $Q_{\text{tot}} \in \{1800, 2600\}$ veh/h, Route 1 remains faster than free-flow Route 2 ($18.5$ min), yielding single-route assignment. For $Q_{\text{tot}} \in \{3400, 4200, 5000\}$ veh/h, both routes share traffic with $|t_1(v_1^*) - t_2(Q_{\text{tot}} - v_1^*)| \le 7.11 \times 10^{-15}$ min.
- **Interpolation & Runge Phenomenon:** At degree $n = 14$, Uniform nodes produce severe Runge oscillations (max error $13,243.6$ veh/h and non-physical negative nighttime volume $-1,011.1$ veh/h), whereas Chebyshev nodes reduce max error by over $61\times$ to $216.1$ veh/h with all positive predictions.
- **Differentiation & Precision:** Central differences on $dt_1/dv$ at $v = C_1 = 2400$ veh/h reach a minimum error of $1.92 \times 10^{-13}$ at $h^* \approx 9.01 \times 10^{-4}$, outperforming forward differences ($1.35 \times 10^{-10}$ at $h^* \approx 3.90 \times 10^{-5}$).

## Key Figures
[figures/fig1_grid_flow_balance.png]
[figures/fig3_wardrop_equilibrium.png]
[figures/fig5_interpolation_24h.png]
[figures/fig6_h_sweep_and_taylor.png]