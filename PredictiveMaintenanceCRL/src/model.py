"""
Model module for Causal Representation Learning.

This module contains the implementation of the CausalVAE model for learning causal
representations from time series data for predictive maintenance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """
    Encoder network for the CausalVAE.
    Maps input sequences to a latent space.
    """
    def __init__(self, input_shape, hidden_dim=128, latent_dim=10):
        """
        Initialize the encoder network
        
        Parameters
        ----------
        input_shape : tuple
            Shape of the input (seq_length, n_features)
        hidden_dim : int
            Dimension of the hidden layers
        latent_dim : int
            Dimension of the latent space
        """
        super(Encoder, self).__init__()
        self.input_shape = input_shape  # (seq_length, n_features)
        
        # Flatten the input
        self.flatten_dim = input_shape[0] * input_shape[1]
        
        # Define encoder layers
        self.encoder = nn.Sequential(
            nn.Linear(self.flatten_dim, hidden_dim*2),
            nn.ReLU(),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.ReLU()
        )
        
        # Mean and log variance for the latent space
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
    def forward(self, x):
        """
        Forward pass through the encoder
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_length, n_features)
            
        Returns
        -------
        mu : torch.Tensor
            Mean of the latent distribution
        logvar : torch.Tensor
            Log variance of the latent distribution
        """
        # x shape: (batch_size, seq_length, n_features)
        batch_size = x.shape[0]
        # Flatten the input
        x = x.view(batch_size, -1)  # shape: (batch_size, flatten_dim)
        
        # Encode
        hidden = self.encoder(x)
        
        # Get latent parameters
        mu = self.fc_mu(hidden)
        logvar = self.fc_logvar(hidden)
        
        return mu, logvar


class Decoder(nn.Module):
    """
    Decoder network for the CausalVAE.
    Maps latent vectors back to the original space.
    """
    def __init__(self, latent_dim, output_shape, hidden_dim=128):
        """
        Initialize the decoder network
        
        Parameters
        ----------
        latent_dim : int
            Dimension of the latent space
        output_shape : tuple
            Shape of the output (seq_length, n_features)
        hidden_dim : int
            Dimension of the hidden layers
        """
        super(Decoder, self).__init__()
        self.latent_dim = latent_dim
        self.output_shape = output_shape  # (seq_length, n_features)
        
        # Flatten dimension for output
        self.flatten_dim = output_shape[0] * output_shape[1]
        
        # Define decoder layers
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim*2),
            nn.ReLU(),
            nn.Linear(hidden_dim*2, self.flatten_dim)
        )
        
    def forward(self, z):
        """
        Forward pass through the decoder
        
        Parameters
        ----------
        z : torch.Tensor
            Latent vectors of shape (batch_size, latent_dim)
            
        Returns
        -------
        x_hat : torch.Tensor
            Reconstructed tensors of shape (batch_size, seq_length, n_features)
        """
        # z shape: (batch_size, latent_dim)
        batch_size = z.shape[0]
        
        # Decode
        x_hat_flat = self.decoder(z)
        
        # Reshape to original dimensions
        x_hat = x_hat_flat.view(batch_size, *self.output_shape)
        
        return x_hat


class CausalVAE(nn.Module):
    """
    Causal Variational Autoencoder for learning causal representations.
    """
    def __init__(self, input_shape, hidden_dim=128, latent_dim=10):
        """
        Initialize the CausalVAE
        
        Parameters
        ----------
        input_shape : tuple
            Shape of the input (seq_length, n_features)
        hidden_dim : int
            Dimension of the hidden layers
        latent_dim : int
            Dimension of the latent space
        """
        super(CausalVAE, self).__init__()
        self.latent_dim = latent_dim
        
        # Define encoder and decoder
        self.encoder = Encoder(input_shape, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, input_shape, hidden_dim)
        
        # Initialize causal adjacency matrix (trainable)
        # This matrix defines the causal relationships between latent variables
        self.causal_adj = nn.Parameter(torch.zeros(latent_dim, latent_dim))
        
    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick to sample from N(mu, var) from N(0, 1)
        
        Parameters
        ----------
        mu : torch.Tensor
            Mean of the latent distribution
        logvar : torch.Tensor
            Log variance of the latent distribution
            
        Returns
        -------
        z : torch.Tensor
            Sampled latent vectors
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
        
    def encode(self, x):
        """
        Encode input x to latent parameters mu and logvar
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_length, n_features)
            
        Returns
        -------
        mu : torch.Tensor
            Mean of the latent distribution
        logvar : torch.Tensor
            Log variance of the latent distribution
        """
        mu, logvar = self.encoder(x)
        return mu, logvar
    
    def decode(self, z):
        """
        Decode latent variable z to reconstruction x_hat
        
        Parameters
        ----------
        z : torch.Tensor
            Latent vectors of shape (batch_size, latent_dim)
            
        Returns
        -------
        x_hat : torch.Tensor
            Reconstructed tensors of shape (batch_size, seq_length, n_features)
        """
        x_hat = self.decoder(z)
        return x_hat
    
    def apply_causal_model(self, z):
        """
        Apply the causal model to latent variables
        This defines causal relationships between latent variables
        
        Parameters
        ----------
        z : torch.Tensor
            Latent vectors of shape (batch_size, latent_dim)
            
        Returns
        -------
        z_causal : torch.Tensor
            Causally transformed latent vectors
        """
        # Apply causal relationships using the adjacency matrix
        # We use the lower triangular part to ensure acyclicity
        causal_adj_mask = torch.tril(torch.ones_like(self.causal_adj), diagonal=-1)
        causal_adj = self.causal_adj * causal_adj_mask
        
        # Apply the causal model (z = z + Az)
        z_causal = z + torch.matmul(z, causal_adj)
        return z_causal
    
    def forward(self, x):
        """
        Forward pass through the VAE
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, seq_length, n_features)
            
        Returns
        -------
        x_hat : torch.Tensor
            Reconstructed tensors of shape (batch_size, seq_length, n_features)
        mu : torch.Tensor
            Mean of the latent distribution
        logvar : torch.Tensor
            Log variance of the latent distribution
        """
        # Encode
        mu, logvar = self.encode(x)
        
        # Sample latent variables
        z = self.reparameterize(mu, logvar)
        
        # Apply causal model
        z_causal = self.apply_causal_model(z)
        
        # Decode
        x_hat = self.decode(z_causal)
        
        return x_hat, mu, logvar


class RULPredictor(nn.Module):
    """
    RUL predictor model that takes latent representations as input.
    """
    def __init__(self, latent_dim, hidden_dim=64):
        """
        Initialize the RUL predictor
        
        Parameters
        ----------
        latent_dim : int
            Dimension of the latent space
        hidden_dim : int
            Dimension of the hidden layers
        """
        super(RULPredictor, self).__init__()
        
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, z):
        """
        Forward pass through the RUL predictor
        
        Parameters
        ----------
        z : torch.Tensor
            Latent vectors of shape (batch_size, latent_dim)
            
        Returns
        -------
        rul : torch.Tensor
            Predicted RUL values of shape (batch_size, 1)
        """
        return self.predictor(z)


def vae_loss(x_hat, x, mu, logvar, beta=1.0):
    """
    VAE loss function with reconstruction loss and KL divergence
    
    Parameters
    ----------
    x_hat : torch.Tensor
        Reconstructed input
    x : torch.Tensor
        Original input
    mu : torch.Tensor
        Mean of latent distribution
    logvar : torch.Tensor
        Log variance of latent distribution
    beta : float
        Weighting factor for KL divergence term
        
    Returns
    -------
    total_loss : torch.Tensor
        Total VAE loss
    recon_loss : torch.Tensor
        Reconstruction loss
    kl_loss : torch.Tensor
        KL divergence loss
    """
    # Flatten input and reconstruction
    batch_size = x.shape[0]
    x_flat = x.view(batch_size, -1)
    x_hat_flat = x_hat.view(batch_size, -1)
    
    # Reconstruction loss (MSE)
    recon_loss = F.mse_loss(x_hat_flat, x_flat, reduction='sum') / batch_size
    
    # KL divergence loss
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    
    # Total loss
    total_loss = recon_loss + beta * kl_loss
    
    return total_loss, recon_loss, kl_loss