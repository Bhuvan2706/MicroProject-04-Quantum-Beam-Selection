# MicroProject-04-Quantum-Beam-Selection

A Python-based radiotherapy planning simulation that selects beam angles by formulating the problem as a QUBO and comparing classical solvers with the Quantum Approximate Optimization Algorithm (QAOA).

The project demonstrates core concepts used in quantum optimisation, including quadratic objectives, QUBO formulation, penalty methods, exact MILP reformulation, simulated annealing, tabu search, Ising Hamiltonians, QAOA and circuit transpilation.

## Project Overview

In radiotherapy, a tumour is treated with beams from several directions. Each beam also delivers dose to the healthy tissue it passes through, so the choice of beam angles decides how well nearby organs are spared.

This simulator chooses **k of N candidate beam angles** so that:

1. The tumour (target) receives the prescribed dose.
2. A nearby organ at risk and the surrounding healthy tissue receive as little dose as possible.

The selection is a binary optimisation problem. The same problem is solved by five classical methods and by QAOA, and every result is compared against the exact optimum.

## Features

- Synthetic 2D phantom with a body, target and organ at risk
- Beam dose model with attenuation and penumbra
- Quadratic dose objective written exactly as a QUBO
- Cardinality constraint enforced with a provably safe penalty weight
- Brute-force search for the exact optimum
- Exact MILP using McCormick linearisation (HiGHS)
- Greedy search with 1-swap local search
- Simulated annealing and tabu search (D-Wave Ocean)
- QUBO-to-Ising conversion and QAOA in Qiskit
- Transpilation cost on all-to-all and heavy-hex layouts
- Penalty weight test that explains the QAOA result
- Dose maps and dose-volume histograms
- Automatic saving of all figures
- Automated unit testing with pytest

## Mathematical Foundations

### 1. Beam Dose Model

For a voxel at lateral distance $\ell$ from a beam's central axis and depth $s$ inside the body, the beam delivers

$$
D_{v,i} = \frac{1}{2}\left[1 - \mathrm{erf}\left(\frac{\ell - w}{\sqrt{2} \sigma}\right)\right] e^{-\mu s}
$$

where $w$ is the field half-width (target radius plus margin), $\sigma$ is the penumbra width and $\mu$ is the attenuation coefficient. Each beam is normalised so that its mean target dose is 1.

The depth $s$ is the distance $t$ back along the beam direction $d$ to the edge of the elliptical body:

$$
\left(\frac{x - t d_x}{a}\right)^2 + \left(\frac{y - t d_y}{b}\right)^2 = 1
$$

### 2. Plan Dose

Each candidate beam has a binary decision variable $x_i$, equal to 1 when the beam is used. Every selected beam delivers the same weight $P/k$, so the dose is linear in $x$:

$$
d = A x, \qquad A = \frac{P}{k} D
$$

### 3. Dose Objective

The plan is scored with a weighted quadratic objective, averaged over each structure:

$$
f(x) = \sum_v w_v (d_v - p_v)^2 = x^\top Q x + c^\top x + \mathrm{const}
$$

$$
Q = A^\top W A, \qquad c = -2 A^\top W p
$$

Target voxels should receive the prescription $P$; organ-at-risk and healthy voxels should receive no dose. The planning problem is therefore already a binary quadratic program.

### 4. QUBO with a Cardinality Penalty

The constraint $\sum_i x_i = k$ is added as a penalty:

$$
E(x) = f(x) + \lambda \left(\sum_i x_i - k\right)^2
$$

Using $x_i^2 = x_i$ for binary variables gives the standard QUBO form:

$$
E(x) = \sum_i a_i x_i + \sum_{i \lt j} b_{ij} x_i x_j + \mathrm{offset}
$$

$$
a_i = Q_{ii} + c_i + \lambda (1 - 2k), \qquad b_{ij} = 2 Q_{ij} + 2 \lambda, \qquad \mathrm{offset} = \mathrm{const} + \lambda k^2
$$

### 5. Safe Penalty Weight

Flipping any single bit changes $f$ by at most

$$
M = \max_i \left( |Q_{ii} + c_i| + \sum_{j \neq i} 2 |Q_{ij}| \right)
$$

If $\lambda > M$, every minimiser of $E$ is feasible. A selection that is $m$ beams away from $k$ can be repaired with $m$ flips, which raise $f$ by at most $mM$ but remove at least $\lambda m^2 > mM$ of penalty. The project uses $\lambda = 1.05 M$.

### 6. Exact MILP Reformulation

Each product $x_i x_j$ is replaced by a continuous variable $y_{ij}$ with the McCormick constraints

$$
y_{ij} \le x_i, \qquad y_{ij} \le x_j, \qquad y_{ij} \ge x_i + x_j - 1, \qquad 0 \le y_{ij} \le 1
$$

With binary $x$, these force $y_{ij} = x_i x_j$ for either sign of $Q_{ij}$. The cardinality constraint is enforced exactly, without a penalty:

$$
\min \sum_i (Q_{ii} + c_i) x_i + \sum_{i \lt j} 2 Q_{ij} y_{ij} \qquad \text{subject to} \qquad \sum_i x_i = k
$$

### 7. Ising Hamiltonian

Substituting $x_i = (1 - z_i)/2$ turns the QUBO into an Ising Hamiltonian:

$$
H = \sum_i h_i Z_i + \sum_{i \lt j} J_{ij} Z_i Z_j, \qquad h_i = -\frac{a_i}{2} - \sum_{j \neq i} \frac{b_{ij}}{4}, \qquad J_{ij} = \frac{b_{ij}}{4}
$$

### 8. Quantum Approximate Optimization Algorithm

QAOA prepares the state

$$
|\gamma, \beta\rangle = \prod_{l=1}^{p} e^{-i \beta_l \sum_j X_j} e^{-i \gamma_l H} |+\rangle^{\otimes n}
$$

and minimises $\langle \gamma, \beta | H | \gamma, \beta \rangle$ with COBYLA. Results are reported with the approximation ratio

$$
r = \frac{E_{\max} - \langle E \rangle}{E_{\max} - E_{\min}}
$$

together with the probability of measuring a feasible plan and the probability of measuring the optimal plan.

## Visualization

The simulator generates two figures.

**Optimal plan**

- **Colour map:** dose in each voxel as a fraction of the prescription
- **Cyan contour:** target
- **Green contour:** organ at risk
- **White contour:** body outline
- **Blue arrows:** selected beam directions
- **Right panel:** dose-volume histogram, the share of each structure receiving at least a given dose

![Optimal Treatment Plan](results/optimal_plan.png)

**QAOA results**

- **Left panel:** approximation ratio, probability of a feasible plan and probability of the optimal plan at each QAOA depth, against random guessing (log scale)
- **Right panel:** two-qubit gate count after transpilation for all-to-all and heavy-hex connectivity

![QAOA Results](results/qaoa_results.png)

The images are saved to `results/optimal_plan.png` and `results/qaoa_results.png`.

## Project Structure

```text
MicroProject-04-Quantum-Beam-Selection/
├── main.py
├── penalty_sweep.py
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── phantom.py
│   ├── qubo.py
│   ├── classical_solvers.py
│   ├── qaoa_solver.py
│   └── visualization.py
├── tests/
│   ├── test_phantom.py
│   ├── test_qubo.py
│   ├── test_classical_solvers.py
│   └── test_qaoa_solver.py
└── results/
    ├── optimal_plan.png
    └── qaoa_results.png
```

**main.py:** Collects user inputs, runs the classical and QAOA studies, prints the results and saves the figures.

**penalty_sweep.py:** Repeats the depth-3 QAOA study with smaller penalty weights.

**src/phantom.py:** Builds the 2D phantom and calculates the dose each beam delivers to every voxel.

**src/qubo.py:** Turns the dose objective into a QUBO, adds the cardinality penalty and calculates the safe penalty weight.

**src/classical_solvers.py:** Implements brute force, the McCormick MILP, greedy local search, simulated annealing and tabu search.

**src/qaoa_solver.py:** Converts the QUBO to an Ising Hamiltonian, runs QAOA in Qiskit and measures the transpiled hardware cost.

**src/visualization.py:** Plots the dose map, the dose-volume histogram and the QAOA results.

**tests/:** Contains automated tests for every module, including exactness checks for each reformulation.

**results/:** Stores the generated figures.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Bhuvan2706/MicroProject-04-Quantum-Beam-Selection.git
cd MicroProject-04-Quantum-Beam-Selection
```

Alternatively, download the repository as a ZIP file and extract it.

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the simulator from the project root:

```bash
python main.py
```

The program prompts for:

1. Number of candidate beams
2. Number of beams to select
3. Organ-at-risk weight
4. Whether to run the QAOA study
5. Number of QAOA candidate beams (qubits)
6. Number of beams to select in the QAOA study
7. Maximum QAOA depth

Close the plan figure window to continue to the QAOA study.

### Example Configuration

| Parameter | Value |
|---|---|
| Candidate beams | 24 |
| Beams to select | 5 |
| Organ-at-risk weight | 2.0 |
| Run QAOA study | y |
| QAOA candidate beams | 10 |
| QAOA beams to select | 3 |
| Maximum QAOA depth | 3 |

### Expected Results

**Classical solvers** (penalty weight 3.9527):

| Method | Selected Beams | Objective | Gap to Best | Runtime |
|---|---|---:|---:|---:|
| Brute force | 0°, 30°, 150°, 210°, 330° | 0.07433 | 0.00% | 0.02 s |
| MILP (McCormick) | 0°, 30°, 150°, 210°, 330° | 0.07433 | 0.00% | 3.2 s |
| Greedy + local search | 0°, 30°, 150°, 210°, 330° | 0.07433 | 0.00% | < 0.01 s |
| Simulated annealing | 30°, 150°, 180°, 210°, 345° | 0.07595 | 2.18% | 0.07 s |
| Tabu search | 0°, 30°, 150°, 210°, 330° | 0.07433 | 0.00% | 0.42 s |

**QAOA** (10 beams, select 3: 120 feasible plans out of 1,024 bitstrings):

| Depth p | Approximation Ratio | P(optimal plan) | P(feasible plan) | CZ Gates (all-to-all) | CZ Gates (heavy-hex) | Circuit Depth (heavy-hex) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.981 | 0.0077 | 0.459 | 90 | 170 | 318 |
| 2 | 0.990 | 0.0104 | 0.642 | 180 | 364 | 595 |
| 3 | 0.991 | 0.0125 | 0.713 | 270 | 530 | 785 |

**Random guess, P(feasible plan):** 0.117  
**Random feasible guess, P(optimal plan):** 0.0167  
**Optimal plans:** 0°, 36°, 144° and its mirror image 36°, 144°, 180° (objective 0.07685)

Runtimes depend on the machine.

### What the Results Show

- The MILP, greedy search and tabu search all find the optimum. Simulated annealing finishes 2.18% worse, because the safe penalty (3.95) is about 50 times the best objective (0.074), which flattens the energy landscape.
- The MILP is exact but slower than brute force at this size, because the McCormick relaxation is weak.
- QAOA learns the constraint: the probability of a feasible plan rises from 0.117 (random) to 0.713 at p = 3.
- Among feasible plans, QAOA finds the optimum no more often than random guessing (0.0125 / 0.713 ≈ 0.018, against 0.017).
- The approximation ratio of 0.99 looks excellent only because infeasible bitstrings carry very large penalty energies.
- With 4,096 shots over 1,024 bitstrings, the samples include nearly every plan, so the best sampled plan is optimal at every depth. The probabilities are the meaningful measure.
- The penalty couples every pair of qubits, so compiling for a heavy-hex layout roughly doubles the number of CZ gates.

### Penalty Weight Test

At the safe penalty weight, QAOA finds the optimal plan among feasible plans no more often than random guessing. This test checks whether the size of the penalty is the reason. It repeats the QAOA study (10 beams, select 3, depth p = 3) and changes only the penalty weight:

```bash
python penalty_sweep.py
```

| Penalty Weight | Fraction of Safe Value | Highest Infeasible Energy | P(feasible plan) | P(optimal plan) Among Feasible Samples |
|---:|---:|---:|---:|---:|
| 4.0619 | 1 | 209.0 | 0.718 | 0.0176 |
| 0.4062 | 0.1 | 29.9 | 0.494 | 0.0239 |
| 0.0406 | 0.01 | 12.0 | 0.445 | 0.0654 |

**Random feasible guess, P(optimal plan):** 0.0167  
**Objective range of feasible plans:** 0.08 to 2.09

The approximation ratio of the same runs, against two random baselines:

| Penalty Weight | QAOA | Random Bitstring | Random Feasible Plan |
|---:|---:|---:|---:|
| 4.0619 | 0.991 | 0.864 | 0.998 |
| 0.4062 | 0.980 | 0.844 | 0.985 |
| 0.0406 | 0.984 | 0.808 | 0.962 |

- The safe penalty hides the objective. Infeasible plans cost up to 209.0, while all feasible plans lie between 0.08 and 2.09, so QAOA learns the constraint but hardly separates good plans from bad ones.
- With a penalty 100 times smaller, the optimal plan's share of feasible samples rises from 0.0176 to 0.0654, about four times the random value.
- The price is fewer feasible plans: 0.445 instead of 0.718.
- The lowest-energy selection is still feasible at all three weights, but only the safe weight guarantees this for every problem.
- A high approximation ratio is weak evidence here. At the safe weight, a random feasible plan scores higher on average (0.998) than QAOA (0.991).

The test covers one problem instance with a fixed random seed. Values can differ slightly from the depth-3 row above, because the optimiser may stop at slightly different angles on another machine.

## Automated Testing

The project uses pytest to validate the physics model, every reformulation step and all solvers.

Run the test suite using:

```bash
python -m pytest tests/ -v
```

The latest local test execution completed successfully:

**84 tests passed.**

The tests cover:

- Phantom geometry and structure masks
- Beam angles, directions and depths
- Dose matrix shape, normalisation and organ sparing
- Agreement between the QUBO objective and a direct dose calculation
- Penalty terms, QUBO coefficients and the D-Wave model
- The safe penalty bound
- Brute force, MILP and heuristic solvers
- QUBO-to-Ising conversion and the Hamiltonian diagonal
- Qiskit bit ordering
- QAOA probabilities, sampling and transpilation
- Invalid inputs

## Technologies Used

- Python
- NumPy
- SciPy
- Matplotlib
- Qiskit
- D-Wave Ocean SDK (dimod, dwave-samplers)
- pytest

## Limitations

This is a simplified planning model rather than a clinical treatment-planning system.

The dose model ignores scatter, the inverse-square law and tissue differences, and every selected beam has the same weight. QAOA is simulated without noise on a classical computer and is limited to 16 qubits. The safe penalty weight is conservative, which makes the problem harder for annealing and QAOA. At this problem size, classical solvers are faster and more accurate than QAOA.

## Future Improvements

- Real planning data from DKFZ's open-source pyRadPlan (TG119 phantom)
- A tighter safe penalty that uses $Q_{ij} \ge 0$ and $c \le 0$
- A tighter MILP with the valid equalities $\sum_{j \neq i} y_{ij} = (k - 1) x_i$
- XY-mixer QAOA with a Dicke-state start, which keeps exactly $k$ beams without a penalty
- CVaR-QAOA
- Noisy simulation with IBM device models and error mitigation
- Beam-weight optimisation after angle selection

## Learning Outcomes

This project strengthens practical understanding of:

- Formulating a real optimisation problem as a QUBO
- Penalty methods and proving that a penalty weight is large enough
- Exact MILP linearisation
- Simulated annealing and tabu search
- Ising Hamiltonians and QAOA in Qiskit
- Circuit transpilation and hardware connectivity
- Fair benchmarking of quantum methods against classical baselines
- Modular Python development and automated testing

## Project Series

This repository is part of a series of Python-based microprojects exploring artificial intelligence, robotics, mathematics, quantum computing and autonomous systems.

**MicroProject 01:** 2D Autonomous Robot Navigation

**MicroProject 02:** Robot Sensor Geometry Simulator

**MicroProject 03:** Two-Link Robotic Arm Simulator — Forward Kinematics (planned)

**MicroProject 04:** Quantum Beam Selection Optimiser

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.