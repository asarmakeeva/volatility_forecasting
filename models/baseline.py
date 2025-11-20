"""
Baseline volatility forecasting models.

This module provides simple baseline models to benchmark GARCH performance against.
If GARCH can't beat these simple methods, it's not adding value.
"""

import numpy as np
import pandas as pd
from tqdm import tqdm


def historical_volatility_forecast(train_data, test_data, window=20, show_progress=True):
    """
    Rolling historical volatility baseline (realized volatility).
    
    Uses rolling standard deviation of returns as the forecast.
    This is the most common baseline in volatility forecasting literature.
    
    Parameters
    ----------
    train_data : pd.Series
        Initial training data (returns in percentage form)
    test_data : pd.Series
        Test period data for rolling forecasts
    window : int, default=20
        Rolling window size in days (20 ≈ 1 month of trading days)
    show_progress : bool, default=True
        Show progress bar during forecasting
        
    Returns
    -------
    pd.Series
        One-step-ahead volatility forecasts (indexed by test dates)
        
    Notes
    -----
    At each point, forecast = std dev of previous 'window' days.
    This is a purely backward-looking model with no GARCH dynamics.
    """
    forecasts = []
    dates = []
    
    # Combine train and test to get full dataset
    full_data = pd.concat([train_data, test_data])
    
    iterator = tqdm(range(len(test_data)), desc="Historical vol forecasting") if show_progress else range(len(test_data))
    
    for i in iterator:
        # Get current date
        current_date = test_data.index[i]
        
        # Get all data up to (but not including) current date
        historical_data = full_data.loc[:current_date].iloc[:-1]
        
        # Calculate rolling std over last 'window' days
        if len(historical_data) >= window:
            forecast_vol = historical_data.iloc[-window:].std()
        else:
            # If not enough data, use all available
            forecast_vol = historical_data.std()
        
        forecasts.append(forecast_vol)
        dates.append(current_date)
    
    return pd.Series(forecasts, index=dates, name='historical_vol_forecast')


def ewma_forecast(train_data, test_data, lambda_param=0.94, show_progress=True):
    """
    Exponentially Weighted Moving Average (EWMA) volatility forecast.
    
    EWMA gives exponentially declining weights to past observations.
    This is RiskMetrics' approach and often competitive with GARCH.
    
    Parameters
    ----------
    train_data : pd.Series
        Initial training data (returns in percentage form)
    test_data : pd.Series
        Test period data for rolling forecasts
    lambda_param : float, default=0.94
        Decay factor (0 < λ < 1). RiskMetrics uses 0.94 for daily data.
        Higher λ = more weight on past, slower decay
    show_progress : bool, default=True
        Show progress bar during forecasting
        
    Returns
    -------
    pd.Series
        One-step-ahead volatility forecasts (indexed by test dates)
        
    Notes
    -----
    Variance forecast: σ²(t+1) = λ·σ²(t) + (1-λ)·r²(t)
    where r(t) is the return at time t.
    
    λ = 0.94 is standard for daily data (implies ~30 day half-life)
    λ = 0.97 is used for longer-term forecasts
    """
    forecasts = []
    dates = []
    
    # Combine train and test to get full dataset
    full_data = pd.concat([train_data, test_data])
    
    # Initialize with sample variance of training data
    ewma_var = train_data.var()
    
    iterator = tqdm(range(len(test_data)), desc="EWMA forecasting") if show_progress else range(len(test_data))
    
    for i in iterator:
        current_date = test_data.index[i]
        
        # Get previous return (the one just before current_date)
        prev_return = full_data.loc[:current_date].iloc[-2] if len(full_data.loc[:current_date]) > 1 else 0
        
        # Update EWMA variance
        ewma_var = lambda_param * ewma_var + (1 - lambda_param) * (prev_return ** 2)
        
        # Convert variance to volatility
        forecast_vol = np.sqrt(ewma_var)
        
        forecasts.append(forecast_vol)
        dates.append(current_date)
    
    return pd.Series(forecasts, index=dates, name='ewma_forecast')


def naive_persistence_forecast(train_data, test_data, window=20, show_progress=True):
    """
    Naive persistence baseline: tomorrow's vol = today's realized vol.
    
    Simplest possible forecast: whatever volatility was observed today
    will persist tomorrow. Surprisingly hard to beat for short horizons.
    
    Parameters
    ----------
    train_data : pd.Series
        Initial training data (returns in percentage form)
    test_data : pd.Series
        Test period data for rolling forecasts
    window : int, default=20
        Window to calculate "today's" realized volatility
    show_progress : bool, default=True
        Show progress bar during forecasting
        
    Returns
    -------
    pd.Series
        One-step-ahead volatility forecasts (indexed by test dates)
        
    Notes
    -----
    This assumes volatility is a random walk - today's value is the 
    best predictor of tomorrow's value.
    """
    forecasts = []
    dates = []
    
    # Combine train and test to get full dataset
    full_data = pd.concat([train_data, test_data])
    
    iterator = tqdm(range(len(test_data)), desc="Naive persistence forecasting") if show_progress else range(len(test_data))
    
    for i in iterator:
        current_date = test_data.index[i]
        
        # Get data up to (but not including) current date
        historical_data = full_data.loc[:current_date].iloc[:-1]
        
        # Today's realized vol = std dev of last 'window' days
        if len(historical_data) >= window:
            realized_vol_today = historical_data.iloc[-window:].std()
        else:
            realized_vol_today = historical_data.std()
        
        # Forecast: tomorrow = today
        forecasts.append(realized_vol_today)
        dates.append(current_date)
    
    return pd.Series(forecasts, index=dates, name='naive_forecast')


def simple_moving_average_forecast(train_data, test_data, window=60, show_progress=True):
    """
    Simple Moving Average (SMA) of realized volatility.
    
    Average of past realized volatilities. Smoother than historical vol
    but less responsive to recent changes.
    
    Parameters
    ----------
    train_data : pd.Series
        Initial training data (returns in percentage form)
    test_data : pd.Series
        Test period data for rolling forecasts
    window : int, default=60
        Window for averaging past volatilities (60 ≈ 3 months)
    show_progress : bool, default=True
        Show progress bar during forecasting
        
    Returns
    -------
    pd.Series
        One-step-ahead volatility forecasts (indexed by test dates)
        
    Notes
    -----
    Calculates realized vol each day, then takes SMA of those vols.
    Different from historical_volatility which calculates vol directly from returns.
    """
    # First calculate daily realized volatilities (20-day rolling std)
    full_data = pd.concat([train_data, test_data])
    realized_vols = full_data.rolling(window=20).std()
    
    forecasts = []
    dates = []
    
    iterator = tqdm(range(len(test_data)), desc="SMA vol forecasting") if show_progress else range(len(test_data))
    
    for i in iterator:
        current_date = test_data.index[i]
        
        # Get realized vols up to (but not including) current date
        past_vols = realized_vols.loc[:current_date].iloc[:-1]
        
        # Take average of last 'window' realized vols
        if len(past_vols) >= window:
            forecast_vol = past_vols.iloc[-window:].mean()
        else:
            forecast_vol = past_vols.mean()
        
        forecasts.append(forecast_vol)
        dates.append(current_date)
    
    return pd.Series(forecasts, index=dates, name='sma_vol_forecast')