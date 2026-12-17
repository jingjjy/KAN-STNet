# KAN-STNet
A Spatiotemporal Prediction Framework via STI-Embedded Kolmogorov-Arnold Networks and Task-Oriented Feature Learning

## Architecture

- **Temporal module**: Chebyshev-KAN (edge-wise learnable Chebyshev
  polynomials) + parallel SeparableConv1D, fused via residual addition.
- **Spatial module**: time-distributed CNN-MLP (locality + translation
  equivariance on the variable axis).
- **Fusion module**: FiLM conditioning (`D_fused = M_time + gamma * M_spatial + beta`)
  followed by a time-distributed MLP that maps to the delay-embedding
  space `D~ ∈ R^{B×n×S}`.
- **Algebraic inversion**: `Matrix2Y` averages anti-diagonals of `D~`
  to recover the `S-1`-step forecast.
- **Losses**: `L_total = λ_tc · L_tc + λ_known · L_known` (structural
  losses only, no direct prediction loss, as per method §3.4).

## Environment

Python 3.7.5, TensorFlow 2.1.0, NumPy 1.21.6, scikit-learn 1.0.2.

```bash
conda create -n kan_stnet python=3.7.5
conda activate kan_stnet
pip install -r requirements.txt

## Installation & Setup
1. Clone Repository
bash
git clone https://github.com/jingjjy/KAN-STNet.git
cd KAN-STNet
2. Create & Activate Conda Environment
bash
conda create --name KAN_STNet python=3.7.5
conda activate KAN_STNet
3. Install Dependencies
bash
pip install h5py==3.8.0 tensorflow==2.1.0 numpy==1.21.6 pillow==9.5.0 scikit-learn==1.0.2
Note: pickle is included in Python 3.7.5 by default, no need to install separately.
Data Preparation
The dataset is provided in the data/ directory.
Before running, you must modify the data path:
Open data_processing.py
Replace DATA_BASE_DIR with your actual project path

## How to Run
Training:

bash
python train.py --dataset lorenz96
python train.py --dataset lorenz_time_invariant
python train.py --dataset ks
Evaluation:

bash
python eval.py --dataset lorenz96 --weights logs/.../weights_epoch_XXXX.h5

## License
This project is released under the **MIT License**.
