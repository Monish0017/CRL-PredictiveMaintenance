"""
Utility functions for the predictive maintenance project.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from model import CausalVAE, RULPredictor


def create_directory(path):
    """
    Create directory if it doesn't exist
    
    Parameters
    ----------
    path : str
        Directory path
    """
    os.makedirs(path, exist_ok=True)


def load_model(model_path, device):
    """
    Load a trained model
    
    Parameters
    ----------
    model_path : str
        Path to the model checkpoint
    device : torch.device
        Device to load the model onto
        
    Returns
    -------
    model : torch.nn.Module
        Loaded model
    """
    # Check if file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Check what type of model to load
    if "vae" in os.path.basename(model_path).lower():
        # Load CausalVAE
        if 'input_shape' not in checkpoint:
            raise ValueError(f"Missing 'input_shape' in checkpoint: {model_path}")
        
        # Get model parameters from checkpoint
        input_shape = checkpoint['input_shape']
        hidden_dim = checkpoint.get('hidden_dim', 128)  # Default if not found
        latent_dim = checkpoint.get('latent_dim', 10)   # Default if not found
        
        # Initialize model
        model = CausalVAE(input_shape, hidden_dim, latent_dim).to(device)
        
    elif "predictor" in os.path.basename(model_path).lower():
        # Load RUL predictor
        if 'latent_dim' not in checkpoint:
            raise ValueError(f"Missing 'latent_dim' in checkpoint: {model_path}")
        
        # Get model parameters from checkpoint
        latent_dim = checkpoint['latent_dim']
        
        # Initialize model
        model = RULPredictor(latent_dim).to(device)
    else:
        raise ValueError(f"Unknown model type: {model_path}")
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Set to evaluation mode
    model.eval()
    
    return model


def visualize_causal_graph(adjacency_matrix, threshold=0.1, save_path=None):
    """
    Visualize the causal graph from the adjacency matrix
    
    Parameters
    ----------
    adjacency_matrix : numpy.ndarray
        Causal adjacency matrix (lower triangular)
    threshold : float
        Threshold for considering an edge (absolute value)
    save_path : str, optional
        Path to save the visualization
        
    Returns
    -------
    None
    """
    # Create directed graph
    G = nx.DiGraph()
    
    # Add nodes
    for i in range(adjacency_matrix.shape[0]):
        G.add_node(i, name=f'z{i+1}')
    
    # Add edges where absolute value > threshold
    for i in range(adjacency_matrix.shape[0]):
        for j in range(adjacency_matrix.shape[1]):
            if i > j and abs(adjacency_matrix[i, j]) > threshold:
                G.add_edge(j, i, weight=adjacency_matrix[i, j])
    
    # Create plot
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)  # For consistent layout
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_size=700, node_color='skyblue', alpha=0.8)
    
    # Draw edges with varying width based on weight
    edge_weights = [abs(G[u][v]['weight']) * 5 for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, width=edge_weights, 
                          edge_color='gray', 
                          arrowstyle='-|>', arrowsize=15)
    
    # Draw labels
    nx.draw_networkx_labels(G, pos, 
                           labels={n: G.nodes[n]['name'] for n in G.nodes()},
                           font_size=12)
    
    plt.title('Causal Graph of Latent Variables')
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_training_curves(train_losses, test_losses, save_path=None):
    """
    Plot training and test loss curves
    
    Parameters
    ----------
    train_losses : list
        Training losses
    test_losses : list
        Test losses
    save_path : str, optional
        Path to save the plot
        
    Returns
    -------
    None
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.title('Training and Test Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_rul_predictions(y_true, y_pred, rmse=None, r2=None, save_path=None):
    """
    Plot actual vs. predicted RUL
    
    Parameters
    ----------
    y_true : numpy.ndarray
        True RUL values
    y_pred : numpy.ndarray
        Predicted RUL values
    rmse : float, optional
        Root mean square error
    r2 : float, optional
        R² score
    save_path : str, optional
        Path to save the plot
        
    Returns
    -------
    None
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([0, np.max(y_true)], [0, np.max(y_true)], 'r--')
    plt.title('Actual vs. Predicted RUL')
    plt.xlabel('Actual RUL')
    plt.ylabel('Predicted RUL')
    
    if rmse is not None and r2 is not None:
        plt.text(0.05, 0.95, f'RMSE: {rmse:.2f}\nR²: {r2:.4f}', 
                 transform=plt.gca().transAxes, verticalalignment='top')
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def plot_latent_trajectories(latent_trajectory, timestamps, rul=None, 
                            top_latents=None, save_path=None):
    """
    Plot trajectories of latent variables over time
    
    Parameters
    ----------
    latent_trajectory : numpy.ndarray
        Latent variable trajectories of shape (timesteps, latent_dim)
    timestamps : numpy.ndarray
        Timestamps
    rul : numpy.ndarray, optional
        RUL values
    top_latents : list, optional
        List of indices of top latent variables to plot
    save_path : str, optional
        Path to save the plot
        
    Returns
    -------
    None
    """
    if top_latents is None:
        # If no top_latents provided, select first 5
        top_latents = range(min(5, latent_trajectory.shape[1]))
    
    plt.figure(figsize=(12, 8))
    
    # Plot latent variables
    for i, latent_idx in enumerate(top_latents):
        plt.subplot(len(top_latents) + (1 if rul is not None else 0), 1, i + 1)
        plt.plot(timestamps, latent_trajectory[:, latent_idx])
        plt.title(f'Latent Variable z{latent_idx+1}')
        plt.xlabel('Cycles')
        plt.ylabel(f'z{latent_idx+1} Value')
        plt.grid(alpha=0.3)
    
    # Plot RUL if provided
    if rul is not None:
        plt.subplot(len(top_latents) + 1, 1, len(top_latents) + 1)
        plt.plot(timestamps, rul)
        plt.title('RUL')
        plt.xlabel('Cycles')
        plt.ylabel('RUL')
        plt.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()