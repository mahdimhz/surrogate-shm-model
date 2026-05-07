# surrogate-shm-model

A data-driven surrogate model that replaces slow FEM simulation of a cantilever
beam with a trained ML model — achieving millisecond inference at FEM-level accuracy.

## What it does

A cantilever beam under point load is described analytically using Euler-Bernoulli
beam theory. This simulator generates 10,000 labeled samples by sweeping input
parameters across realistic engineering ranges. Two surrogate models — XGBoost and
a small MLP — are trained to predict structural responses from those inputs.
Inference time is benchmarked against the analytical simulator.

## Physics

Euler-Bernoulli beam theory (point load at free end):

  I  = (b × h³) / 12                         [second moment of area, m⁴]
  δ  = (F × L³) / (3 × E × I)                [tip deflection, m]
  σ  = (F × L × (h/2)) / I                   [max bending stress, Pa]
  f₁ = (1/2π) × √(3EI / (ρ × A × L³))       [first natural frequency, Hz]

## Inputs (features)

| Parameter        | Symbol | Range         | Unit |
|------------------|--------|---------------|------|
| Beam length      | L      | 0.5 – 3.0     | m    |
| Cross-sec width  | b      | 0.01 – 0.10   | m    |
| Cross-sec height | h      | 0.01 – 0.10   | m    |
| Young's modulus  | E      | 70e9 – 210e9  | Pa   |
| Applied load     | F      | 100 – 10000   | N    |
| Density          | rho    | 2700 – 7850   | kg/m³|

## Outputs (targets)

| Response           | Symbol | Unit |
|--------------------|--------|------|
| Tip deflection     | delta  | m    |
| Max bending stress | sigma  | Pa   |
| Natural frequency  | f1     | Hz   |

## Models

- XGBoost regressor (MultiOutputRegressor wrapper)
- MLP regressor (PyTorch, 3 hidden layers)
- Benchmark: surrogate inference vs simulator throughput

## Results

See `notebooks/surrogate_model.ipynb` for full training results, plots, and benchmark.

## Stack

Python · NumPy · XGBoost · PyTorch · scikit-learn · Pandas · Matplotlib
