"""
Preprocessing module for NASA turbofan engine dataset.

This module contains functions for loading, preprocessing, and creating sequences from
the NASA turbofan engine dataset for predictive maintenance using Causal Representation Learning.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_cmapss_data(dataset_id='FD001', data_dir='../data/raw'):
    """
    Load the CMAPSS dataset files for the specified dataset ID
    
    Parameters
    ----------
    dataset_id : str
        Dataset ID, one of 'FD001', 'FD002', 'FD003', 'FD004'
    data_dir : str
        Directory containing the raw data files
        
    Returns
    -------
    train_df : pandas.DataFrame
        Training data
    test_df : pandas.DataFrame
        Test data
    rul_df : pandas.DataFrame
        RUL values for the test data
    """
    train_file = os.path.join(data_dir, f'train_{dataset_id}.txt')
    test_file = os.path.join(data_dir, f'test_{dataset_id}.txt')
    rul_file = os.path.join(data_dir, f'RUL_{dataset_id}.txt')
    
    # Check if files exist
    if not os.path.exists(train_file):
        raise FileNotFoundError(f"File not found: {train_file}")
    
    # The files have no headers and are space-delimited
    # The last column contains NaN values, so we exclude it
    train_df = pd.read_csv(train_file, sep=' ', header=None).iloc[:, :-1]
    test_df = pd.read_csv(test_file, sep=' ', header=None).iloc[:, :-1]
    rul_df = pd.read_csv(rul_file, sep=' ', header=None).dropna(axis=1)
    
    # Add column names
    cols = ['unit_number', 'time_in_cycles', 'op_set_1', 'op_set_2', 'op_set_3'] + \
           ['s'+str(i) for i in range(1, 22)]
    
    train_df.columns = cols
    test_df.columns = cols
    
    return train_df, test_df, rul_df

def compute_rul(train_df, test_df, rul_df):
    """
    Compute Remaining Useful Life (RUL) for training and test data
    
    Parameters
    ----------
    train_df : pandas.DataFrame
        Training data
    test_df : pandas.DataFrame
        Test data
    rul_df : pandas.DataFrame
        RUL values for the test data
        
    Returns
    -------
    train_df : pandas.DataFrame
        Training data with RUL column
    test_df : pandas.DataFrame
        Test data with RUL column
    """
    # For training data, RUL = max_cycle - current_cycle
    rul_train = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    rul_train.columns = ['unit_number', 'max_cycle']
    train_df = train_df.merge(rul_train, on='unit_number')
    train_df['RUL'] = train_df['max_cycle'] - train_df['time_in_cycles']
    train_df = train_df.drop(columns=['max_cycle'])
    
    # For test data, the RUL values are provided separately
    # Convert RUL dataframe to a dictionary for easier lookup
    test_rul_dict = {i+1: rul_df.iloc[i, 0] for i in range(len(rul_df))}
    
    # Add RUL to test data - for test data, we need to add the max_cycle to the provided RUL
    test_max_cycles = test_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    test_max_cycles.columns = ['unit_number', 'max_cycle']
    
    # Add RUL to test data
    test_df = test_df.merge(test_max_cycles, on='unit_number')
    test_df['RUL'] = test_df.apply(lambda x: test_rul_dict.get(x['unit_number'], 0) + 
                                  (x['max_cycle'] - x['time_in_cycles']), axis=1)
    test_df = test_df.drop(columns=['max_cycle'])
    
    return train_df, test_df

def normalize_data(train_df, test_df, feature_cols=None):
    """
    Normalize the operational settings and sensor measurements
    
    Parameters
    ----------
    train_df : pandas.DataFrame
        Training data
    test_df : pandas.DataFrame
        Test data
    feature_cols : list
        List of feature columns to normalize. If None, all operational settings and 
        sensor measurements are normalized.
        
    Returns
    -------
    train_df : pandas.DataFrame
        Normalized training data
    test_df : pandas.DataFrame
        Normalized test data
    scaler : sklearn.preprocessing.StandardScaler
        The fitted scaler
    """
    if feature_cols is None:
        feature_cols = ['op_set_1', 'op_set_2', 'op_set_3'] + \
                      ['s'+str(i) for i in range(1, 22)]
    
    # Create and fit the scaler on the training data
    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])
    
    return train_df, test_df, scaler

def smooth_data(df, window_size=5, cols=None):
    """
    Apply a moving average to smooth noisy sensor readings
    
    Parameters
    ----------
    df : pandas.DataFrame
        Data to smooth
    window_size : int
        Size of the moving average window
    cols : list
        List of columns to smooth. If None, all sensor columns are smoothed.
        
    Returns
    -------
    df : pandas.DataFrame
        Smoothed data
    """
    if cols is None:
        cols = ['s'+str(i) for i in range(1, 22)]
    
    for unit in df['unit_number'].unique():
        mask = df['unit_number'] == unit
        df.loc[mask, cols] = df.loc[mask, cols].rolling(
            window=window_size, min_periods=1, center=True).mean()
    
    return df

def create_sequences(df, seq_length=30, target_col='RUL', feature_cols=None):
    """
    Create sequences of fixed length from the dataframe.
    Each sequence has an associated target value (RUL at the end of the sequence).
    
    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe containing the time series data
    seq_length : int
        The length of each sequence
    target_col : str
        The name of the target column
    feature_cols : list
        The names of the feature columns to include in the sequences
        
    Returns
    -------
    sequences : numpy.ndarray
        Array of shape (n_sequences, seq_length, n_features)
    targets : numpy.ndarray
        Array of shape (n_sequences,) containing target values
    """
    if feature_cols is None:
        feature_cols = ['op_set_1', 'op_set_2', 'op_set_3'] + \
                      ['s'+str(i) for i in range(1, 22)]
    
    sequences, targets = [], []
    
    for unit in df['unit_number'].unique():
        unit_data = df[df['unit_number'] == unit].sort_values('time_in_cycles')
        
        if len(unit_data) < seq_length:
            continue  # Skip units with too few cycles
        
        features = unit_data[feature_cols].values
        targets_unit = unit_data[target_col].values
        
        # Create sequences with sliding window
        for i in range(len(features) - seq_length + 1):
            sequences.append(features[i:i+seq_length])
            targets.append(targets_unit[i+seq_length-1])  # Target is RUL at the end of the sequence
    
    return np.array(sequences), np.array(targets)

def prepare_data(dataset_id='FD001', data_dir='../data/raw', seq_length=30, 
                window_size=5, save_dir='../data/processed'):
    """
    Full data preparation pipeline
    
    Parameters
    ----------
    dataset_id : str
        Dataset ID, one of 'FD001', 'FD002', 'FD003', 'FD004'
    data_dir : str
        Directory containing the raw data files
    seq_length : int
        Length of sequences to create
    window_size : int
        Size of the moving average window for smoothing
    save_dir : str
        Directory to save processed data
        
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
    # Load data
    train_df, test_df, rul_df = load_cmapss_data(dataset_id, data_dir)
    
    # Compute RUL
    train_df, test_df = compute_rul(train_df, test_df, rul_df)
    
    # Normalize data
    feature_cols = ['op_set_1', 'op_set_2', 'op_set_3'] + ['s'+str(i) for i in range(1, 22)]
    train_df, test_df, _ = normalize_data(train_df, test_df, feature_cols)
    
    # Smooth data
    train_df = smooth_data(train_df, window_size)
    test_df = smooth_data(test_df, window_size)
    
    # Create sequences
    X_train, y_train = create_sequences(train_df, seq_length, 'RUL', feature_cols)
    X_test, y_test = create_sequences(test_df, seq_length, 'RUL', feature_cols)
    
    # Save processed data
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f'{dataset_id}_train.npy'), X_train)
    np.save(os.path.join(save_dir, f'{dataset_id}_test.npy'), X_test)
    np.save(os.path.join(save_dir, f'{dataset_id}_train_rul.npy'), y_train)
    np.save(os.path.join(save_dir, f'{dataset_id}_test_rul.npy'), y_test)
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Example usage
    X_train, X_test, y_train, y_test = prepare_data('FD001')
    print(f"Training sequences shape: {X_train.shape}")
    print(f"Test sequences shape: {X_test.shape}")