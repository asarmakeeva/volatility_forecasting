"""
GARCH and EGARCH volatility forecasting functions.

This module provides expanding window forecasting capabilities for GARCH family models
using the arch library.
"""

import numpy as np
import pandas as pd
from arch import arch_model
from tqdm import tqdm


def expanding_forecast_garch(train_data, test_data, p=1, q=1, dist='normal', show_progress=True):
    """
    Perform expanding window GARCH volatility forecasting.
    
    Parameters
    ----------
    train_data : pd.Series
        Initial training data (returns in percentage form)
    test_data : pd.Series
        Test period data for expanding forecasts
    p : int, default=1
        GARCH lag order for squared residuals
    q : int, default=1  
        GARCH lag order for lagged variance
    dist : str, default='normal'
        Error distribution ('normal', 't', 'skewt', 'ged')
    show_progress : bool, default=True
        Show progress bar during forecasting
        
    Returns
    -------
    pd.Series
        One-step-ahead volatility forecasts (indexed by test dates)
        
    Notes
    -----
    Uses expanding window: at each step, refit model on all data up to that point.
    Returns volatility (standard deviation), not variance.
    """
    forecasts = []
    dates = []
    
    # Combine train and test to get full dataset
    full_data = pd.concat([train_data, test_data])
    
    iterator = tqdm(range(len(test_data)), desc="GARCH forecasting") if show_progress else range(len(test_data))
    
    for i in iterator:
        # All data up to this test point
        current_data = full_data.loc[:test_data.index[i]]
        
        # Fit GARCH model on expanding window
        model = arch_model(current_data, vol='Garch', p=p, q=q, dist=dist)
        fitted = model.fit(disp='off', show_warning=False)
        
        # One-step-ahead forecast
        forecast = fitted.forecast(horizon=1)
        forecast_var = forecast.variance.values[-1, 0]
        forecast_vol = np.sqrt(forecast_var)  # Convert variance to volatility
        
        forecasts.append(forecast_vol)
        dates.append(test_data.index[i])
    
    return pd.Series(forecasts, index=dates, name='garch_forecast')


def expanding_forecast_egarch(train_data, test_data, p=1, o=1, q=1, show_progress=True):
    """
    Perform expanding window EGARCH volatility forecasting.
    
    Parameters
    ----------
    train_data : pd.Series
        Initial training data (returns in percentage form)
    test_data : pd.Series
        Test period data for expanding forecasts
    p : int, default=1
        EGARCH lag order for squared residuals
    o : int, default=1
        EGARCH asymmetry/leverage term order
    q : int, default=1
        EGARCH lag order for lagged log variance
    show_progress : bool, default=True
        Show progress bar during forecasting
        
    Returns
    -------
    pd.Series
        One-step-ahead volatility forecasts (indexed by test dates)
        
    Notes
    -----
    EGARCH captures leverage effect: negative returns increase volatility more than 
    positive returns of the same magnitude.
    Uses expanding window approach.
    """
    forecasts = []
    dates = []
    
    # Combine train and test to get full dataset  
    full_data = pd.concat([train_data, test_data])
    
    iterator = tqdm(range(len(test_data)), desc="EGARCH forecasting") if show_progress else range(len(test_data))
    
    for i in iterator:
        # All data up to this test point
        current_data = full_data.loc[:test_data.index[i]]
        
        # Fit EGARCH model on expanding window
        model = arch_model(current_data, vol='EGARCH', p=p, o=o, q=q)
        fitted = model.fit(disp='off', show_warning=False)
        
        # One-step-ahead forecast
        forecast = fitted.forecast(horizon=1)
        forecast_var = forecast.variance.values[-1, 0]
        forecast_vol = np.sqrt(forecast_var)
        
        forecasts.append(forecast_vol)
        dates.append(test_data.index[i])
    
    return pd.Series(forecasts, index=dates, name='egarch_forecast')