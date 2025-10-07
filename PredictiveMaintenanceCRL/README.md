# Predictive Maintenance with Causal Representation Learning

This project implements a predictive maintenance solution using Causal Representation Learning (CRL) on the NASA Turbofan Engine Degradation Simulation Dataset. The goal is to predict Remaining Useful Life (RUL) of engines by learning the causal factors that lead to degradation.

## Overview

In predictive maintenance, understanding the causal factors behind equipment failure is crucial. This project uses a Variational Autoencoder (VAE) with a causal structure to learn latent causal factors from sensor data and then predict the Remaining Useful Life (RUL) of engines.

The key benefits of using Causal Representation Learning for predictive maintenance are:
- **Interpretability**: Understanding which factors cause degradation
- **Intervention simulation**: Ability to simulate "what-if" maintenance scenarios
- **Transferability**: Models can generalize better to new operating conditions

## Dataset

The project uses the [NASA Turbofan Engine Degradation Simulation Dataset](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) (CMAPSS), which contains run-to-failure data for multiple turbofan engines. The dataset includes:

- Engine operational settings
- 21 sensor measurements
- Time series data (multiple cycles for each engine)
- Ground truth Remaining Useful Life (RUL) values

The project starts with FD001 (simplest dataset with a single operating condition and fault mode) and can be extended to the more complex datasets (FD002-FD004).

## Project Structure

```
PredictiveMaintenanceCRL/
│
├── data/
│   ├── raw/                  # Original downloaded files (do NOT modify)
│   │   ├── train_FD001.txt
│   │   ├── test_FD001.txt
│   │   ├── RUL_FD001.txt
│   │   └── ... (FD002-FD004)
│   └── processed/            # Preprocessed datasets, sequences, RUL values
│       ├── FD001_train.npy
│       ├── FD001_test.npy
│       └── FD001_rul.npy
│
├── notebooks/                # For exploratory analysis, visualizations, quick experiments
│   └── EDA_FD001.ipynb
│
├── src/                      # Source code for training, preprocessing, evaluation
│   ├── __init__.py
│   ├── preprocessing.py      # Functions: load data, compute RUL, normalize, create sequences
│   ├── model.py              # CRL model (CausalVAE, regression, etc.)
│   ├── train.py              # Training script for CausalVAE + RUL predictor
│   ├── evaluate.py           # Evaluation: RMSE, R², latent factor analysis
│   └── utils.py              # Helper functions: plotting, saving/loading models
│
├── checkpoints/              # Saved trained models / weights
│   └── vae_fd001.pth
│
├── results/                  # Performance metrics, plots, latent factor visualizations
│   ├── FD001_loss_curve.png
│   └── FD001_latent_analysis.png
│
├── requirements.txt          # Python dependencies
├── README.md                 # Project description
└── run_project.py            # Main script to run full pipeline end-to-end
```

## Installation

1. Clone the repository
2. Create a virtual environment and install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Download the [CMAPSS dataset](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) and place the files in the `data/raw/` directory.

## Usage

### Running the full pipeline

To run the complete pipeline (preprocessing, training, evaluation):

```
python run_project.py --dataset_id FD001
```

### Options

- `--dataset_id`: Dataset ID, one of 'FD001', 'FD002', 'FD003', 'FD004' (default: 'FD001')
- `--skip_preprocessing`: Skip data preprocessing
- `--skip_training`: Skip model training
- `--skip_evaluation`: Skip model evaluation
- `--num_epochs`: Number of training epochs (default: 50)
- `--latent_dim`: Dimension of latent space (default: 10)

For a full list of options:
```
python run_project.py --help
```

### Running individual steps

For data preprocessing:
```
python src/preprocessing.py
```

For model training:
```
python src/train.py --dataset_id FD001
```

For model evaluation:
```
python src/evaluate.py --model_path checkpoints/vae_FD001.pth --predictor_path checkpoints/rul_predictor_FD001.pth
```

## Approach

1. **Data preprocessing**:
   - Compute Remaining Useful Life (RUL) for training data
   - Normalize operational settings and sensor measurements
   - Create sequences for time series modeling

2. **Model architecture**:
   - CausalVAE: Learns latent causal factors from sensor data
   - RUL Predictor: Predicts RUL based on the learned latent factors

3. **Model training**:
   - Train CausalVAE with reconstruction loss + KL divergence
   - Train RUL predictor on latent representations

4. **Evaluation and analysis**:
   - Evaluate RUL prediction using RMSE and R²
   - Analyze latent factors to understand causal relationships
   - Visualize how latent factors evolve over engine lifecycle

## Results

- The model achieves good performance in predicting RUL
- Latent factors capture meaningful aspects of engine degradation
- Causal structure provides insights into how different factors influence each other

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- NASA Prognostics Center of Excellence (PCoE) for the CMAPSS dataset
- The causal representation learning approach is inspired by recent advancements in causality and deep learning