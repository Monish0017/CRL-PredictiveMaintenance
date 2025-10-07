"""
Evaluation script for CausalVAE model for predictive maintenance.

This module provides functions for evaluating model performance and analyzing the
learned latent space to understand the causal factors of engine degradation.
"""

import os
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from tqdm import tqdm

from model import CausalVAE, RULPredictor
from utils import create_directory, load_model, visualize_causal_graph


def evaluate_rul_prediction(model, predictor, dataloader, device):
    """
    Evaluate the RUL prediction performance
    
    Parameters
    ----------
    model : CausalVAE
        Trained CausalVAE model
    predictor : RULPredictor
        Trained RUL predictor
    dataloader : torch.utils.data.DataLoader
        Test dataloader
    device : torch.device
        Device to evaluate on
        
    Returns
    -------
    y_true : numpy.ndarray
        True RUL values
    y_pred : numpy.ndarray
        Predicted RUL values
    rmse : float
        Root mean square error
    r2 : float
        R² score
    """
    # Set models to evaluation mode
    model.eval()
    predictor.eval()
    
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for data, target in tqdm(dataloader, desc="Evaluating RUL prediction"):
            data, target = data.to(device), target.to(device)
            
            # Get latent representation
            mu, _ = model.encode(data)
            
            # Apply causal model to get causal latent representations
            z = model.apply_causal_model(mu)
            
            # Predict RUL
            pred = predictor(z)
            
            # Store results
            y_true.append(target.cpu().numpy())
            y_pred.append(pred.cpu().numpy())
    
    # Concatenate results
    y_true = np.vstack(y_true)
    y_pred = np.vstack(y_pred)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return y_true, y_pred, rmse, r2


def analyze_latent_factors(model, predictor, dataloader, device, results_dir):
    """
    Analyze the latent factors learned by the model
    
    Parameters
    ----------
    model : CausalVAE
        Trained CausalVAE model
    predictor : RULPredictor
        Trained RUL predictor
    dataloader : torch.utils.data.DataLoader
        Dataloader
    device : torch.device
        Device to analyze on
    results_dir : str
        Directory to save results
        
    Returns
    -------
    latent_data : pandas.DataFrame
        Dataframe with latent variables and RUL
    feature_importance : dict
        Dictionary with feature importance for each latent variable
    """
    # Create results directory
    create_directory(results_dir)
    
    # Set models to evaluation mode
    model.eval()
    predictor.eval()
    
    # Extract causal adjacency matrix
    causal_adj = model.causal_adj.detach().cpu().numpy()
    causal_adj_masked = causal_adj * np.tril(np.ones_like(causal_adj), k=-1)
    
    # Plot causal adjacency matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(causal_adj_masked, annot=True, cmap='coolwarm', 
                xticklabels=[f'z{i+1}' for i in range(model.latent_dim)],
                yticklabels=[f'z{i+1}' for i in range(model.latent_dim)])
    plt.title('Causal Adjacency Matrix (Directed from Column to Row)')
    plt.xlabel('Cause')
    plt.ylabel('Effect')
    plt.savefig(os.path.join(results_dir, 'causal_adjacency.png'))
    plt.close()
    
    # Visualize causal graph
    visualize_causal_graph(causal_adj_masked, threshold=0.1, 
                          save_path=os.path.join(results_dir, 'causal_graph.png'))
    
    # Extract latent representations from all data
    latent_vars = []
    targets = []
    inputs = []
    
    with torch.no_grad():
        for data, target in tqdm(dataloader, desc="Extracting latent representations"):
            data, target = data.to(device), target.to(device)
            
            # Get latent representation
            mu, _ = model.encode(data)
            
            # Apply causal model to get causal latent representations
            z = model.apply_causal_model(mu)
            
            latent_vars.append(z.cpu().numpy())
            targets.append(target.cpu().numpy())
            inputs.append(data.cpu().numpy())
    
    latent_vars = np.vstack(latent_vars)
    targets = np.vstack(targets)
    inputs = np.vstack(inputs)
    
    # Create dataframe with latent variables and RUL
    latent_cols = [f'z{i+1}' for i in range(model.latent_dim)]
    latent_data = pd.DataFrame(latent_vars, columns=latent_cols)
    latent_data['RUL'] = targets
    
    # Analyze correlation between latent variables and RUL
    corr_with_rul = latent_data.corr()['RUL'].drop('RUL').sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    corr_with_rul.plot(kind='bar')
    plt.title('Correlation of Latent Variables with RUL')
    plt.xlabel('Latent Variable')
    plt.ylabel('Correlation Coefficient')
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(os.path.join(results_dir, 'latent_rul_correlation.png'))
    plt.close()
    
    # Analyze feature importance if the predictor has linear weights
    feature_importance = {}
    
    if hasattr(predictor.predictor[-1], 'weight'):
        weights = predictor.predictor[-1].weight.data.cpu().numpy()[0]
        importance = np.abs(weights)
        
        # Normalize importance
        importance = importance / np.sum(importance)
        
        for i, (var, imp) in enumerate(zip(latent_cols, importance)):
            feature_importance[var] = imp
        
        # Sort by importance
        feature_importance = dict(sorted(feature_importance.items(), 
                                        key=lambda x: x[1], reverse=True))
        
        # Plot feature importance
        plt.figure(figsize=(10, 6))
        plt.bar(feature_importance.keys(), feature_importance.values())
        plt.title('Importance of Latent Factors for RUL Prediction')
        plt.xlabel('Latent Factor')
        plt.ylabel('Normalized Importance')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'latent_importance.png'))
        plt.close()
    
    # Analyze correlation between latent variables and input features
    # by averaging each sequence and computing correlation
    
    # Compute the average sensor readings for each sample
    # (average over the sequence length)
    avg_inputs = np.mean(inputs, axis=1)
    
    # Assuming each input has shape (seq_len, n_features)
    n_features = avg_inputs.shape[1]
    feature_names = ['op_1', 'op_2', 'op_3'] + [f's{i+1}' for i in range(1, n_features - 2)]
    
    # Compute correlation between latent variables and sensor readings
    correlations = np.zeros((model.latent_dim, n_features))
    
    for i in range(model.latent_dim):
        for j in range(n_features):
            correlations[i, j] = np.corrcoef(latent_vars[:, i], avg_inputs[:, j])[0, 1]
    
    # Plot correlation heatmap
    plt.figure(figsize=(16, 10))
    sns.heatmap(correlations, cmap='coolwarm', center=0,
                xticklabels=feature_names,
                yticklabels=latent_cols)
    plt.title('Correlation between Latent Variables and Sensor Readings')
    plt.xlabel('Sensors and Operational Settings')
    plt.ylabel('Latent Variables')
    plt.savefig(os.path.join(results_dir, 'latent_sensor_correlation.png'))
    plt.close()
    
    return latent_data, feature_importance


def analyze_trajectory(model, predictor, test_df, seq_length, feature_cols, device, results_dir):
    """
    Analyze the trajectory of latent variables for a single engine
    
    Parameters
    ----------
    model : CausalVAE
        Trained CausalVAE model
    predictor : RULPredictor
        Trained RUL predictor
    test_df : pandas.DataFrame
        Test data dataframe
    seq_length : int
        Sequence length
    feature_cols : list
        List of feature column names
    device : torch.device
        Device to analyze on
    results_dir : str
        Directory to save results
        
    Returns
    -------
    None
    """
    # Create results directory
    create_directory(results_dir)
    
    # Set models to evaluation mode
    model.eval()
    predictor.eval()
    
    # Select a sample engine from test data (choose the one with most cycles)
    engine_counts = test_df.groupby('unit_number').size()
    sample_engine_id = engine_counts.idxmax()
    sample_engine_data = test_df[test_df['unit_number'] == sample_engine_id].sort_values('time_in_cycles')
    
    print(f"Analyzing trajectory for engine {sample_engine_id} with {len(sample_engine_data)} cycles")
    
    # Create sequences from this engine data
    seq_data = []
    timestamps = []
    ruls = []
    
    for i in range(len(sample_engine_data) - seq_length + 1):
        seq = sample_engine_data.iloc[i:i+seq_length][feature_cols].values
        seq_data.append(seq)
        timestamps.append(sample_engine_data.iloc[i+seq_length-1]['time_in_cycles'])
        ruls.append(sample_engine_data.iloc[i+seq_length-1]['RUL'])
    
    if not seq_data:
        print("Not enough data for the sample engine to create sequences")
        return
    
    # Convert to tensor
    seq_tensor = torch.tensor(np.array(seq_data), dtype=torch.float32).to(device)
    
    # Extract latent representations
    latent_trajectory = []
    rul_predictions = []
    
    with torch.no_grad():
        for seq in tqdm(seq_tensor, desc="Analyzing trajectory"):
            # Add batch dimension
            seq = seq.unsqueeze(0)
            
            # Get latent representation
            mu, _ = model.encode(seq)
            
            # Apply causal model
            z = model.apply_causal_model(mu)
            
            # Predict RUL
            pred = predictor(z)
            
            latent_trajectory.append(z.cpu().numpy()[0])
            rul_predictions.append(pred.item())
    
    latent_trajectory = np.array(latent_trajectory)
    rul_predictions = np.array(rul_predictions)
    
    # Create dataframe for trajectory
    latent_cols = [f'z{i+1}' for i in range(model.latent_dim)]
    trajectory_df = pd.DataFrame(latent_trajectory, columns=latent_cols)
    trajectory_df['timestamp'] = timestamps
    trajectory_df['true_rul'] = ruls
    trajectory_df['pred_rul'] = rul_predictions
    
    # Find most important latent variables based on correlation with RUL
    corr_with_rul = trajectory_df.corr()['true_rul'].drop(['timestamp', 'true_rul', 'pred_rul']).abs()
    top_latents = corr_with_rul.sort_values(ascending=False).index[:5].tolist()
    
    # Plot trajectory of top latent variables
    plt.figure(figsize=(14, 10))
    
    # Plot latent variables
    for i, latent in enumerate(top_latents):
        plt.subplot(len(top_latents) + 1, 1, i + 1)
        plt.plot(trajectory_df['timestamp'], trajectory_df[latent])
        plt.title(f'Trajectory of {latent} (corr with RUL: {corr_with_rul[latent]:.3f})')
        plt.xlabel('Cycles')
        plt.ylabel(f'{latent} Value')
        plt.grid(alpha=0.3)
    
    # Plot RUL (true and predicted)
    plt.subplot(len(top_latents) + 1, 1, len(top_latents) + 1)
    plt.plot(trajectory_df['timestamp'], trajectory_df['true_rul'], 'b-', label='True RUL')
    plt.plot(trajectory_df['timestamp'], trajectory_df['pred_rul'], 'r--', label='Predicted RUL')
    plt.title('True vs Predicted RUL')
    plt.xlabel('Cycles')
    plt.ylabel('RUL')
    plt.grid(alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'engine_{sample_engine_id}_trajectory.png'))
    plt.close()
    
    # Save trajectory data
    trajectory_df.to_csv(os.path.join(results_dir, f'engine_{sample_engine_id}_trajectory.csv'), index=False)
    
    print(f"Trajectory analysis saved to {results_dir}")


def evaluate_model(model_path, predictor_path, dataset_id, data_dir, results_dir):
    """
    Evaluate the model on the test set and analyze latent factors
    
    Parameters
    ----------
    model_path : str
        Path to the trained CausalVAE model
    predictor_path : str
        Path to the trained RUL predictor
    dataset_id : str
        Dataset ID, one of 'FD001', 'FD002', 'FD003', 'FD004'
    data_dir : str
        Directory containing processed data
    results_dir : str
        Directory to save results
        
    Returns
    -------
    rmse : float
        Root mean square error
    r2 : float
        R² score
    """
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    X_test = np.load(os.path.join(data_dir, f'{dataset_id}_test.npy'))
    y_test = np.load(os.path.join(data_dir, f'{dataset_id}_test_rul.npy'))
    
    print(f"Test data shape: {X_test.shape}")
    
    # Convert to tensors
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    # Create dataloader
    test_dataset = torch.utils.data.TensorDataset(X_test_tensor, y_test_tensor)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Load models
    model = load_model(model_path, device)
    predictor = load_model(predictor_path, device)
    
    # Evaluate RUL prediction
    y_true, y_pred, rmse, r2 = evaluate_rul_prediction(model, predictor, test_loader, device)
    
    print(f"RUL Prediction - RMSE: {rmse:.4f}, R²: {r2:.4f}")
    
    # Plot actual vs. predicted RUL
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([0, np.max(y_true)], [0, np.max(y_true)], 'r--')
    plt.title(f'Actual vs. Predicted RUL - Test Data')
    plt.xlabel('Actual RUL')
    plt.ylabel('Predicted RUL')
    plt.text(0.05, 0.95, f'RMSE: {rmse:.2f}\nR²: {r2:.4f}', 
             transform=plt.gca().transAxes, verticalalignment='top')
    plt.savefig(os.path.join(results_dir, f'{dataset_id}_predictions.png'))
    plt.close()
    
    # Analyze latent factors
    latent_data, feature_importance = analyze_latent_factors(model, predictor, test_loader, device, results_dir)
    
    # Print most important latent factors
    print("\nTop 5 most important latent factors:")
    for i, (var, imp) in enumerate(list(feature_importance.items())[:5]):
        print(f"{var}: {imp:.4f}")
    
    return rmse, r2


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate CausalVAE model for predictive maintenance')
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained CausalVAE model')
    parser.add_argument('--predictor_path', type=str, required=True,
                        help='Path to trained RUL predictor')
    parser.add_argument('--dataset_id', type=str, default='FD001',
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID')
    parser.add_argument('--data_dir', type=str, default='../data/processed',
                        help='Directory containing processed data')
    parser.add_argument('--results_dir', type=str, default='../results',
                        help='Directory to save results')
    
    args = parser.parse_args()
    
    # Evaluate model
    evaluate_model(args.model_path, args.predictor_path, args.dataset_id, 
                  args.data_dir, args.results_dir)