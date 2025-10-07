"""
Training script for CausalVAE model for predictive maintenance.
"""

import os
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging

from model import CausalVAE, RULPredictor, vae_loss

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_data(dataset_id='FD001', data_dir='../data/processed'):
    """
    Load preprocessed data
    
    Parameters
    ----------
    dataset_id : str
        Dataset ID, one of 'FD001', 'FD002', 'FD003', 'FD004'
    data_dir : str
        Directory containing the processed data files
        
    Returns
    -------
    X_train : numpy.ndarray
        Training sequences
    X_test : numpy.ndarray
        Test sequences
    y_train : numpy.ndarray
        Training targets
    y_test : numpy.ndarray
        Test targets
    """
    X_train = np.load(os.path.join(data_dir, f'{dataset_id}_train.npy'))
    X_test = np.load(os.path.join(data_dir, f'{dataset_id}_test.npy'))
    y_train = np.load(os.path.join(data_dir, f'{dataset_id}_train_rul.npy'))
    y_test = np.load(os.path.join(data_dir, f'{dataset_id}_test_rul.npy'))
    
    return X_train, X_test, y_train, y_test

def prepare_dataloaders(X_train, X_test, y_train, y_test, batch_size=64):
    """
    Prepare dataloaders for training and testing
    
    Parameters
    ----------
    X_train : numpy.ndarray
        Training sequences
    X_test : numpy.ndarray
        Test sequences
    y_train : numpy.ndarray
        Training targets
    y_test : numpy.ndarray
        Test targets
    batch_size : int
        Batch size
        
    Returns
    -------
    train_loader : torch.utils.data.DataLoader
        Training dataloader
    test_loader : torch.utils.data.DataLoader
        Test dataloader
    """
    # Convert to torch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    
    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def train_vae(model, train_loader, test_loader, device, args):
    """
    Train the CausalVAE model
    
    Parameters
    ----------
    model : CausalVAE
        The CausalVAE model
    train_loader : torch.utils.data.DataLoader
        Training dataloader
    test_loader : torch.utils.data.DataLoader
        Test dataloader
    device : torch.device
        Device to train on
    args : argparse.Namespace
        Arguments
        
    Returns
    -------
    model : CausalVAE
        Trained CausalVAE model
    train_losses : list
        Training losses
    test_losses : list
        Test losses
    """
    # Set up optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # For recording losses
    train_losses = []
    test_losses = []
    recon_losses = []
    kl_losses = []
    
    # Create directories for saving
    os.makedirs(args.save_dir, exist_ok=True)
    results_dir = os.path.join(args.save_dir, '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Training loop
    for epoch in range(args.num_epochs):
        # Training
        model.train()
        epoch_loss = 0
        epoch_recon_loss = 0
        epoch_kl_loss = 0
        
        for data, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} - Training"):
            data = data.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            x_hat, mu, logvar = model(data)
            
            # Compute loss
            loss, recon_loss, kl_loss = vae_loss(x_hat, data, mu, logvar, args.beta)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Track losses
            epoch_loss += loss.item()
            epoch_recon_loss += recon_loss.item()
            epoch_kl_loss += kl_loss.item()
        
        # Average losses for the epoch
        avg_loss = epoch_loss / len(train_loader)
        avg_recon_loss = epoch_recon_loss / len(train_loader)
        avg_kl_loss = epoch_kl_loss / len(train_loader)
        
        # Store losses
        train_losses.append(avg_loss)
        recon_losses.append(avg_recon_loss)
        kl_losses.append(avg_kl_loss)
        
        # Evaluation
        model.eval()
        test_loss = 0
        
        with torch.no_grad():
            for data, _ in tqdm(test_loader, desc=f"Epoch {epoch+1}/{args.num_epochs} - Testing"):
                data = data.to(device)
                
                # Forward pass
                x_hat, mu, logvar = model(data)
                
                # Compute loss
                loss, _, _ = vae_loss(x_hat, data, mu, logvar, args.beta)
                
                # Track loss
                test_loss += loss.item()
        
        # Average test loss
        avg_test_loss = test_loss / len(test_loader)
        test_losses.append(avg_test_loss)
        
        # Print progress
        logger.info(f"Epoch {epoch+1}/{args.num_epochs}: "
                   f"Train Loss={avg_loss:.4f}, "
                   f"Recon={avg_recon_loss:.4f}, "
                   f"KL={avg_kl_loss:.4f}, "
                   f"Test Loss={avg_test_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % args.save_interval == 0:
            checkpoint_path = os.path.join(args.save_dir, f"vae_{args.dataset_id}_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss
            }, checkpoint_path)
            logger.info(f"Checkpoint saved to {checkpoint_path}")
    
    # Save final model
    final_model_path = os.path.join(args.save_dir, f"vae_{args.dataset_id}.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_shape': model.encoder.input_shape,
        'hidden_dim': model.encoder.encoder[2].in_features,  # Extracting hidden_dim from model
        'latent_dim': model.latent_dim
    }, final_model_path)
    logger.info(f"Final model saved to {final_model_path}")
    
    # Plot and save training curves
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(train_losses, label='Train')
    plt.plot(test_losses, label='Test')
    plt.title('Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.plot(recon_losses, label='Reconstruction')
    plt.plot(kl_losses, label='KL Divergence')
    plt.title('Component Losses')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    loss_curve_path = os.path.join(results_dir, f"{args.dataset_id}_loss_curve.png")
    plt.savefig(loss_curve_path)
    logger.info(f"Loss curves saved to {loss_curve_path}")
    
    return model, train_losses, test_losses

def train_rul_predictor(model, train_loader, test_loader, device, args):
    """
    Train a RUL predictor on the latent space of the CausalVAE
    
    Parameters
    ----------
    model : CausalVAE
        Trained CausalVAE model
    train_loader : torch.utils.data.DataLoader
        Training dataloader
    test_loader : torch.utils.data.DataLoader
        Test dataloader
    device : torch.device
        Device to train on
    args : argparse.Namespace
        Arguments
        
    Returns
    -------
    predictor : RULPredictor
        Trained RUL predictor
    train_rmse : float
        Training RMSE
    test_rmse : float
        Test RMSE
    """
    # Initialize the RUL predictor
    predictor = RULPredictor(model.latent_dim).to(device)
    
    # Set up optimizer
    optimizer = optim.Adam(predictor.parameters(), lr=args.lr)
    
    # For recording losses
    train_losses = []
    test_losses = []
    
    # Extract latent representations
    logger.info("Extracting latent representations...")
    model.eval()
    
    X_train_latent = []
    y_train_latent = []
    
    X_test_latent = []
    y_test_latent = []
    
    with torch.no_grad():
        for data, target in tqdm(train_loader, desc="Processing training data"):
            data, target = data.to(device), target.to(device)
            mu, _ = model.encode(data)
            X_train_latent.append(mu)
            y_train_latent.append(target)
            
        for data, target in tqdm(test_loader, desc="Processing test data"):
            data, target = data.to(device), target.to(device)
            mu, _ = model.encode(data)
            X_test_latent.append(mu)
            y_test_latent.append(target)
    
    X_train_latent = torch.cat(X_train_latent, dim=0)
    y_train_latent = torch.cat(y_train_latent, dim=0)
    
    X_test_latent = torch.cat(X_test_latent, dim=0)
    y_test_latent = torch.cat(y_test_latent, dim=0)
    
    # Create new dataloaders for the latent representations
    latent_train_dataset = TensorDataset(X_train_latent, y_train_latent)
    latent_test_dataset = TensorDataset(X_test_latent, y_test_latent)
    
    latent_train_loader = DataLoader(latent_train_dataset, batch_size=args.batch_size, shuffle=True)
    latent_test_loader = DataLoader(latent_test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Training loop
    for epoch in range(args.num_epochs // 2):  # Use fewer epochs for the predictor
        # Training
        predictor.train()
        epoch_loss = 0
        
        for latent, target in tqdm(latent_train_loader, desc=f"Epoch {epoch+1}/{args.num_epochs//2} - Training"):
            latent, target = latent.to(device), target.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            pred = predictor(latent)
            
            # Compute loss (MSE)
            loss = torch.nn.functional.mse_loss(pred, target)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            # Track loss
            epoch_loss += loss.item()
        
        # Average loss for the epoch
        avg_loss = epoch_loss / len(latent_train_loader)
        train_losses.append(avg_loss)
        
        # Evaluation
        predictor.eval()
        test_loss = 0
        
        with torch.no_grad():
            for latent, target in tqdm(latent_test_loader, desc=f"Epoch {epoch+1}/{args.num_epochs//2} - Testing"):
                latent, target = latent.to(device), target.to(device)
                
                # Forward pass
                pred = predictor(latent)
                
                # Compute loss
                loss = torch.nn.functional.mse_loss(pred, target)
                
                # Track loss
                test_loss += loss.item()
        
        # Average test loss
        avg_test_loss = test_loss / len(latent_test_loader)
        test_losses.append(avg_test_loss)
        
        # Print progress
        logger.info(f"Predictor Epoch {epoch+1}/{args.num_epochs//2}: "
                   f"Train Loss={avg_loss:.4f}, "
                   f"Test Loss={avg_test_loss:.4f}")
    
    # Save final predictor model
    final_predictor_path = os.path.join(args.save_dir, f"rul_predictor_{args.dataset_id}.pth")
    torch.save({
        'model_state_dict': predictor.state_dict(),
        'latent_dim': model.latent_dim
    }, final_predictor_path)
    logger.info(f"Final predictor saved to {final_predictor_path}")
    
    # Evaluate final performance
    predictor.eval()
    train_preds = []
    test_preds = []
    
    with torch.no_grad():
        for latent, target in latent_train_loader:
            latent = latent.to(device)
            pred = predictor(latent)
            train_preds.append(pred.cpu().numpy())
        
        for latent, target in latent_test_loader:
            latent = latent.to(device)
            pred = predictor(latent)
            test_preds.append(pred.cpu().numpy())
    
    train_preds = np.vstack(train_preds)
    test_preds = np.vstack(test_preds)
    
    # Calculate RMSE
    train_rmse = np.sqrt(np.mean((train_preds - y_train_latent.cpu().numpy()) ** 2))
    test_rmse = np.sqrt(np.mean((test_preds - y_test_latent.cpu().numpy()) ** 2))
    
    logger.info(f"Final Predictor Performance - Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}")
    
    # Plot and save predictions
    results_dir = os.path.join(args.save_dir, '..', 'results')
    
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test_latent.cpu().numpy(), test_preds, alpha=0.5)
    plt.plot([0, np.max(y_test_latent.cpu().numpy())], [0, np.max(y_test_latent.cpu().numpy())], 'r--')
    plt.title(f'Actual vs. Predicted RUL - Test Data')
    plt.xlabel('Actual RUL')
    plt.ylabel('Predicted RUL')
    plt.text(0.05, 0.95, f'RMSE: {test_rmse:.2f}', 
             transform=plt.gca().transAxes, verticalalignment='top')
    
    pred_path = os.path.join(results_dir, f"{args.dataset_id}_predictions.png")
    plt.savefig(pred_path)
    logger.info(f"Prediction plot saved to {pred_path}")
    
    return predictor, train_rmse, test_rmse

def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(description='Train CausalVAE for predictive maintenance')
    
    parser.add_argument('--dataset_id', type=str, default='FD001', 
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID')
    parser.add_argument('--data_dir', type=str, default='../data/processed',
                        help='Directory containing processed data')
    parser.add_argument('--save_dir', type=str, default='../checkpoints',
                        help='Directory to save models')
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension')
    parser.add_argument('--latent_dim', type=int, default=10,
                        help='Latent dimension')
    parser.add_argument('--beta', type=float, default=1.0,
                        help='Beta parameter for KL weight')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='Save model every N epochs')
    parser.add_argument('--no_cuda', action='store_true',
                        help='Disable CUDA')
    
    args = parser.parse_args()
    
    # Set device
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create save directory if it doesn't exist
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    logger.info(f"Loading data from {args.data_dir}...")
    X_train, X_test, y_train, y_test = load_data(args.dataset_id, args.data_dir)
    logger.info(f"Training data shape: {X_train.shape}")
    logger.info(f"Test data shape: {X_test.shape}")
    
    # Prepare dataloaders
    train_loader, test_loader = prepare_dataloaders(X_train, X_test, y_train, y_test, args.batch_size)
    
    # Initialize model
    input_shape = (X_train.shape[1], X_train.shape[2])  # (seq_length, n_features)
    model = CausalVAE(input_shape, args.hidden_dim, args.latent_dim).to(device)
    logger.info(f"Initialized CausalVAE with latent dimension {args.latent_dim}")
    
    # Train CausalVAE
    logger.info("Training CausalVAE...")
    model, train_losses, test_losses = train_vae(model, train_loader, test_loader, device, args)
    
    # Train RUL predictor
    logger.info("Training RUL predictor...")
    predictor, train_rmse, test_rmse = train_rul_predictor(model, train_loader, test_loader, device, args)
    
    logger.info("Training complete!")
    logger.info(f"Final CausalVAE model saved to {os.path.join(args.save_dir, f'vae_{args.dataset_id}.pth')}")
    logger.info(f"Final RUL predictor saved to {os.path.join(args.save_dir, f'rul_predictor_{args.dataset_id}.pth')}")
    logger.info(f"RUL prediction performance - Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}")

if __name__ == "__main__":
    main()