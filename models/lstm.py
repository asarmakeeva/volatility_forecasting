from typing import Tuple, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class VolLSTM(nn.Module):
    """
    Multi-feature LSTM for volatility forecasting.
    
    Input shape:  (batch, seq_len, input_size)
    Output shape: (batch, 1)
    """

    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last time step
        out = self.fc(out)
        return out


def _make_lstm_dataset(
    df: pd.DataFrame,
    target_col: str,
    lookback: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Turn multivariate time series into (X, y) windows for LSTM.
    
    Parameters
    ----------
    df : pd.DataFrame
        Time series with multiple features
    target_col : str
        Name of column to predict
    lookback : int
        Number of past days for input window
        
    Returns
    -------
    X : np.ndarray
        Shape (n_samples, lookback, n_features)
    y : np.ndarray
        Shape (n_samples,)
    """
    values = df.values.astype(float)
    target_idx = df.columns.get_loc(target_col)
    
    X, y = [], []
    
    for i in range(lookback, len(values)):
        X.append(values[i - lookback:i, :])  # all features
        y.append(values[i, target_idx])  # только target
    
    X = np.array(X)
    y = np.array(y)
    return X, y


def lstm_volatility_forecast(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    target_col: str = 'realized_vol',
    lookback: int = 30,
    epochs: int = 50,
    lr: float = 1e-3,
    hidden_size: int = 64,
    batch_size: int = 32,
    patience: int = 10,  # для early stopping
) -> pd.Series:
    """
    Train multivariate LSTM on features and produce volatility forecasts.
    
    Parameters
    ----------
    train_features : pd.DataFrame
        Training features (must include target_col)
    test_features : pd.DataFrame
        Test features
    target_col : str
        Name of column to predict
    lookback : int
        Number of past days for input window
    epochs : int
        Max training epochs
    lr : float
        Learning rate
    hidden_size : int
        LSTM hidden dimension
    batch_size : int
        Training batch size
    patience : int
        Early stopping patience
        
    Returns
    -------
    pd.Series
        Forecasts aligned with test_features.index
    """
    assert target_col in train_features.columns
    assert target_col in test_features.columns
    assert list(train_features.columns) == list(test_features.columns)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1) Concatenate for continuous timeline
    full_features = pd.concat([train_features, test_features]).sort_index()
    
    # 2) Scaling - compute stats from TRAIN only
    means = train_features.mean()
    stds = train_features.std()
    
    # Handle zero std
    stds = stds.replace(0, 1)
    
    # Scale both train and full using train stats
    scaled_train = (train_features - means) / stds
    scaled_full = (full_features - means) / stds
    
    # 3) Build training dataset
    X_train, y_train = _make_lstm_dataset(scaled_train, target_col, lookback)
    
    if len(X_train) == 0:
        raise ValueError(f"Not enough data. Need at least {lookback} points.")
    
    # Split train into train/val for early stopping
    val_split = int(0.8 * len(X_train))
    X_train_split = X_train[:val_split]
    y_train_split = y_train[:val_split]
    X_val = X_train[val_split:]
    y_val = y_train[val_split:]
    
    X_train_tensor = torch.from_numpy(X_train_split).float().to(device)
    y_train_tensor = torch.from_numpy(y_train_split).float().unsqueeze(-1).to(device)
    X_val_tensor = torch.from_numpy(X_val).float().to(device)
    y_val_tensor = torch.from_numpy(y_val).float().unsqueeze(-1).to(device)
    
    # 4) Model
    input_size = train_features.shape[1]
    model = VolLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=2,
        dropout=0.2,
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    
    # 5) Training with early stopping
    best_val_loss = float('inf')
    best_state = model.state_dict().copy() 
    patience_counter = 0
    
    model.train()
    n_batches = int(np.ceil(len(X_train_tensor) / batch_size))
    
    for epoch in range(epochs):
        # Training
        perm = torch.randperm(len(X_train_tensor))
        X_epoch = X_train_tensor[perm]
        y_epoch = y_train_tensor[perm]
        
        epoch_loss = 0.0
        for b in range(n_batches):
            start = b * batch_size
            end = min((b + 1) * batch_size, len(X_epoch))
            
            xb = X_epoch[start:end]
            yb = y_epoch[start:end]
            
            optimizer.zero_grad()
            preds = model(xb)
            loss = loss_fn(preds, yb)
            # Check for NaN loss
            if torch.isnan(loss):
                print(f"NaN loss at epoch {epoch+1}, stopping training")
                break
            
            loss.backward()
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_loss += loss.item() * (end - start)
        # Break if NaN detected
        if torch.isnan(loss):
            break
        
        epoch_loss /= len(X_train_tensor)
        
        # Validation
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_tensor)
            val_loss = loss_fn(val_preds, y_val_tensor).item()
        model.train()
        
        print(f"Epoch {epoch+1}/{epochs} - train_loss: {epoch_loss:.6f}, val_loss: {val_loss:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            best_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    model.load_state_dict(best_state)
    
    # 6) Walk-forward forecasting
    model.eval()
    forecasts = []
    test_dates = test_features.index
    
    target_idx = train_features.columns.get_loc(target_col)
    target_mean = means[target_col]
    target_std = stds[target_col]
    
    with torch.no_grad():
        for current_date in test_dates:
            past_scaled = scaled_full.loc[:current_date].iloc[:-1]
            
            if len(past_scaled) < lookback:
                forecasts.append(np.nan)
                continue
            
            window = past_scaled.iloc[-lookback:].values
            window = window.reshape(1, lookback, -1)
            window_tensor = torch.from_numpy(window).float().to(device)
            
            pred_scaled = model(window_tensor).cpu().numpy()[0, 0]
            pred = pred_scaled * target_std + target_mean
            forecasts.append(pred)
    
    return pd.Series(forecasts, index=test_dates, name="lstm_forecast")