# Evolutionary Computation

Implementations from an evolutionary computation course: classical optimizers as a baseline, then genetic algorithms and differential evolution on standard benchmark functions (Rosenbrock, Rastrigin and others).

## Contents

| Folder | What's inside |
|---|---|
| [`Classical Optimization Methods/`](Classical%20Optimization%20Methods) | Continuous hill climber, gradient descent and Newton's method, checked against `scipy.optimize`. |
| [`Evolutionary Algorithms/`](Evolutionary%20Algorithms) | Genetic algorithms with **binary encoding** (encode/decode) and **real encoding** (SBX crossover, polynomial mutation, binary tournament), plus a comparison script. |
| [`MO_Problems/`](MO_Problems) | Constrained problems with penalty functions (`09/`) and **differential evolution** vs a real-coded GA (`10/`). |
| [`GA_results/`](GA_results) | Run logs, CSV/JSON results and convergence/contour plots. |

## Setup

```bash
pip install numpy scipy matplotlib
python "Evolutionary Algorithms/real_encoding.py"
```

## References

- K. Deb, R. B. Agrawal. *Simulated Binary Crossover for Continuous Search Space.* Complex Systems, 1995.
- R. Storn, K. Price. *Differential Evolution: a simple and efficient heuristic for global optimization over continuous spaces.* J. Global Optimization, 1997.
