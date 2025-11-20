import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

from models.garch_model import expanding_forecast_egarch, expanding_forecast_garch
from models.baseline import historical_volatility_forecast
from models.lstm import lstm_volatility_forecast
from sklearn.metrics import mean_squared_error, mean_absolute_error


def parse_args():
    parser = argparse.ArgumentParser(description='Volatility Forecasting with GARCH, EGARCH, and LSTM')
    
    parser.add_argument('--data', type=str, required=True,
                        help='Path to input CSV file (e.g., data/SPY.csv)')
    parser.add_argument('--train_end', type=str, default='2025-06-30',
                        help='Last date for training data (YYYY-MM-DD)')
    parser.add_argument('--test_start', type=str, default='2025-07-01',
                        help='First date for testing data (YYYY-MM-DD)')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save results')
    parser.add_argument('--lookback', type=int, default=30,
                        help='Lookback window for LSTM')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of epochs for LSTM training')
    parser.add_argument('--vol_window', type=int, default=20,
                        help='Window for realized volatility calculation')

    
    return parser.parse_args()


def prepare_data(df, vol_window=20):
    df = df.copy()
    df['returns'] = df['close'].pct_change() * 100
    df['returns_squared'] = df['returns'] ** 2
    df['abs_returns'] = df['returns'].abs()
    df['volume_change'] = df['volume'].pct_change()
    df['high_low_range'] = (df['high'] - df['low']) / df['close']
    df['close_open_range'] = (df['close'] - df['open']) / df['open']
    df['realized_vol'] = df['returns'].rolling(vol_window).std()
    
    return df.dropna()


def run_forecasts(train, test, train_df, test_df, lookback=30, epochs=20):
    """Run all forecasting models"""
    print("\n" + "="*60)
    print("Running forecasts...")
    print("="*60)
    
    print("\n[1/4] GARCH(1,1)...")
    garch_forecast = expanding_forecast_garch(
        train, test, p=1, q=1, dist='normal', show_progress=True
    )
    
    print("\n[2/4] EGARCH(1,1,1)...")
    egarch_forecast = expanding_forecast_egarch(
        train, test, p=1, o=1, q=1, show_progress=True
    )
    
    print("\n[3/4] Historical Volatility...")
    historical_vol_forecast = historical_volatility_forecast(
        train, test, window=20, show_progress=True
    )
    
    print("\n[4/4] LSTM...")
    lstm_features = ['realized_vol', 'returns', 'returns_squared', 'abs_returns', 
                     'volume_change', 'high_low_range', 'close_open_range']
    
    lstm_forecast = lstm_volatility_forecast(
            train_features=train_df,  
            test_features=test_df,
            target_col='realized_vol', 
            lookback=lookback,
            epochs=epochs,
            lr=1e-3,
            hidden_size=32,
        )
    
    return garch_forecast, egarch_forecast, historical_vol_forecast, lstm_forecast

def evaluate_models(results_df, skip_lstm=False):
    """Calculate and print evaluation metrics"""
    print("\n" + "="*60)
    print("Model Performance (Test Set)")
    print("="*60)
    
    models = ['garch_forecast', 'egarch_forecast', 'historical_vol_forecast']
    if not skip_lstm and 'lstm_forecast' in results_df.columns:
        models.append('lstm_forecast')
    
    metrics = []
    for col in models:
        realized = results_df['realized_vol'].dropna()
        forecast = results_df[col].dropna()
        
        # Align indices
        common_idx = realized.index.intersection(forecast.index)
        
        if len(common_idx) == 0:
            print(f"{col:30s} - SKIPPED (no valid forecasts)")
            metrics.append({
                'model': col.replace('_forecast', '').upper(),
                'MSE': np.nan,
                'RMSE': np.nan,
                'MAE': np.nan,
                'QLIKE': np.nan,
                'R2': np.nan,
                'Bias': np.nan,
                'n_samples': 0
            })
            continue
        
        realized = realized.loc[common_idx]
        forecast = forecast.loc[common_idx]
        
        # Additional check: remove any remaining NaNs
        mask = ~(realized.isna() | forecast.isna())
        realized = realized[mask]
        forecast = forecast[mask]
        
        if len(realized) == 0:
            print(f"{col:30s} - SKIPPED (no valid forecasts after NaN removal)")
            metrics.append({
                'model': col.replace('_forecast', '').upper(),
                'MSE': np.nan,
                'RMSE': np.nan,
                'MAE': np.nan,
                'QLIKE': np.nan,
                'R2': np.nan,
                'Bias': np.nan,
                'n_samples': 0
            })
            continue
        
        # Standard metrics
        mse = mean_squared_error(realized, forecast)
        mae = mean_absolute_error(realized, forecast)
        rmse = np.sqrt(mse)
        
        # QLIKE (Quasi-Likelihood) - lower is better
        # QLIKE = log(forecast) + realized²/forecast
        # Requires positive values
        if (forecast > 0).all() and (realized > 0).all():
            qlike = np.mean(np.log(forecast) + (realized**2) / forecast)
        else:
            qlike = np.nan
        
        # R² (coefficient of determination)
        # 1 = perfect, 0 = baseline (mean), negative = worse than mean
        ss_res = np.sum((realized - forecast)**2)
        ss_tot = np.sum((realized - realized.mean())**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
        
        # Bias (mean forecast error)
        # Positive = overprediction, Negative = underprediction
        bias = np.mean(forecast - realized)
        
        metrics.append({
            'model': col.replace('_forecast', '').upper(),
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'QLIKE': qlike,
            'R2': r2,
            'Bias': bias,
            'n_samples': len(realized)
        })
        
        print(f"{col:30s} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}, QLIKE: {qlike:.4f} (n={len(realized)})")

    # Additional analysis: Forecast skill metrics
    print("\n" + "="*60)
    print("Forecast Skill Analysis")
    print("="*60)

    for metric_row in metrics:
        if metric_row['n_samples'] > 0:
            model_name = metric_row['model']
            r2 = metric_row['R2']
            bias = metric_row['Bias']
            
            # Interpretation
            if r2 > 0.3:
                skill = "Strong"
            elif r2 > 0.1:
                skill = "Moderate"
            elif r2 > 0:
                skill = "Weak"
            else:
                skill = "Poor"
            
            bias_direction = "overpredicts" if bias > 0 else "underpredicts"
            
            print(f"{model_name:15s}: {skill:10s} (R²={r2:.3f}), {bias_direction} by {abs(bias):.4f}")
    
    return pd.DataFrame(metrics)



def main():
    args = parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Extract ticker name from input file
    ticker = Path(args.data).stem  # e.g., 'SPY' from 'data/SPY.csv'
    
    print(f"\n{'='*60}")
    print(f"Volatility Forecasting: {ticker}")
    print(f"{'='*60}")
    
    # Load and prepare data
    print(f"\nLoading data from: {args.data}")
    df = pd.read_csv(args.data, parse_dates=['date'], index_col='date')
    df = prepare_data(df, vol_window=args.vol_window)
    
    # Split data
    train_end = args.train_end
    test_start = args.test_start
    
    train = df.loc[:train_end, 'returns']
    test = df.loc[test_start:, 'returns']
    train_df = df.loc[train.index]
    test_df = df.loc[test.index]
    
    print(f"\nData split:")
    print(f"  Training: {train.index[0].date()} to {train.index[-1].date()} ({len(train)} days)")
    print(f"  Testing:  {test.index[0].date()} to {test.index[-1].date()} ({len(test)} days)")
    
    # Run forecasts
    garch_forecast, egarch_forecast, historical_vol_forecast, lstm_forecast = run_forecasts(
        train, test, train_df, test_df, 
        lookback=args.lookback, 
        epochs=args.epochs
    )
    
    # Combine results
    results_df = pd.DataFrame({
        'realized_vol': df.loc[test.index, 'realized_vol'],
        'garch_forecast': garch_forecast.values,
        'egarch_forecast': egarch_forecast.values,
        'historical_vol_forecast': historical_vol_forecast.values,
        'lstm_forecast': lstm_forecast.values,
    })
    
    # Save forecasts
    forecast_file = output_dir / f'{ticker}_forecasts.csv'
    results_df.to_csv(forecast_file, index_label='date')
    print(f"\nForecasts saved to: {forecast_file}")
    
    # Evaluate and save metrics
    metrics_df = evaluate_models(results_df)
    metrics_file = output_dir / f'{ticker}_metrics.csv'
    metrics_df.to_csv(metrics_file, index=False)
    print(f"Metrics saved to: {metrics_file}")
    
    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()