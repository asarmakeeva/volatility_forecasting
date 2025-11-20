"""
Functions for evaluating and visualizing volatility forecasts
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error


def evaluate_models(results_df, skip_lstm=False, verbose=True):
    """
    Calculate evaluation metrics for volatility forecasts
    
    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame with columns: realized_vol, garch_forecast, egarch_forecast, etc.
    skip_lstm : bool
        Whether to skip LSTM evaluation
    verbose : bool
        Whether to print results
        
    Returns
    -------
    pd.DataFrame
        Metrics for each model
    """
    if verbose:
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
            if verbose:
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
        
        # Remove any remaining NaNs
        mask = ~(realized.isna() | forecast.isna())
        realized = realized[mask]
        forecast = forecast[mask]
        
        if len(realized) == 0:
            if verbose:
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
        
        # QLIKE (Quasi-Likelihood)
        if (forecast > 0).all() and (realized > 0).all():
            qlike = np.mean(np.log(forecast) + (realized**2) / forecast)
        else:
            qlike = np.nan
        
        # R² (coefficient of determination)
        ss_res = np.sum((realized - forecast)**2)
        ss_tot = np.sum((realized - realized.mean())**2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
        
        # Bias (mean forecast error)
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
        
        if verbose:
            print(f"{col:30s} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, "
                  f"R²: {r2:.4f}, QLIKE: {qlike:.4f} (n={len(realized)})")
    
    # Forecast skill analysis
    if verbose:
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
                
                print(f"{model_name:15s}: {skill:10s} (R²={r2:.3f}), "
                      f"{bias_direction} by {abs(bias):.4f}")
    
    return pd.DataFrame(metrics)


def plot_volatility_forecasts(ticker, results_dir='results', save=True, figsize=(14, 6)):
    """
    Plot realized vs forecasted volatilities for a single ticker
    
    Parameters
    ----------
    ticker : str
        Ticker symbol (e.g., 'SPY', 'AAPL')
    results_dir : str or Path
        Directory containing forecast CSV files
    save : bool
        Whether to save the plot to file
    figsize : tuple
        Figure size (width, height)
    """
    filepath = Path(results_dir) / f'{ticker}_forecasts.csv'
    results_df = pd.read_csv(filepath, parse_dates=['date'], index_col='date')
    
    plt.figure(figsize=figsize)
    
    # Realized volatility - THICK BLACK LINE
    plt.plot(results_df.index, results_df['realized_vol'], 
             label='Realized Volatility', linewidth=2.5, color='black', zorder=5)
    
    # Model forecasts with distinct colors
    model_config = {
        'garch_forecast': {'color': '#1f77b4', 'label': 'GARCH'},
        'egarch_forecast': {'color': '#d62728', 'label': 'EGARCH'},
        'historical_vol_forecast': {'color': '#2ca02c', 'label': 'HISTORICAL_VOL'},
        'lstm_forecast': {'color': '#ff7f0e', 'label': 'LSTM'}
    }
    
    for col, config in model_config.items():
        if col in results_df.columns:
            plt.plot(results_df.index, results_df[col], 
                    label=config['label'],
                    linewidth=1.8,
                    color=config['color'],
                    alpha=0.85)
    
    plt.xlabel("Date", fontsize=12, fontweight='bold')
    plt.ylabel("Volatility (%)", fontsize=12, fontweight='bold')
    plt.title(f"{ticker} - Realized vs Forecasted Volatility", 
              fontsize=14, fontweight='bold', pad=15)
    
    plt.legend(loc='upper right', fontsize=10, framealpha=0.95, 
               edgecolor='gray', fancybox=True)
    
    plt.grid(alpha=0.3, linestyle='--', linewidth=0.5)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save:
        output_file = Path(results_dir) / f'{ticker}_forecast_plot.png'
        plt.savefig(output_file, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"Saved plot to: {output_file}")
    
    plt.show()


def plot_all_tickers(tickers, results_dir='results'):
    """
    Plot forecasts for multiple tickers separately
    
    Parameters
    ----------
    tickers : list of str
        List of ticker symbols
    results_dir : str or Path
        Directory containing forecast CSV files
    """
    for ticker in tickers:
        try:
            plot_volatility_forecasts(ticker, results_dir=results_dir)
        except FileNotFoundError:
            print(f"⚠️  File not found for {ticker}, skipping...")
        except Exception as e:
            print(f"⚠️  Error plotting {ticker}: {e}")


def plot_comparison_grid(tickers, results_dir='results', save=True, figsize=(16, 10)):
    """
    Create a grid of subplots comparing multiple tickers
    
    Parameters
    ----------
    tickers : list of str
        List of ticker symbols (max 6 recommended)
    results_dir : str or Path
        Directory containing forecast CSV files
    save : bool
        Whether to save the plot
    figsize : tuple
        Figure size (width, height)
    """
    n_tickers = len(tickers)
    n_cols = 2
    n_rows = (n_tickers + 1) // 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = axes.flatten() if n_tickers > 1 else [axes]
    
    model_config = {
        'garch_forecast': {'color': '#1f77b4', 'label': 'GARCH'},
        'egarch_forecast': {'color': '#d62728', 'label': 'EGARCH'},
        'historical_vol_forecast': {'color': '#2ca02c', 'label': 'HISTORICAL'},
        'lstm_forecast': {'color': '#ff7f0e', 'label': 'LSTM'}
    }
    
    for idx, ticker in enumerate(tickers):
        ax = axes[idx]
        
        try:
            filepath = Path(results_dir) / f'{ticker}_forecasts.csv'
            results_df = pd.read_csv(filepath, parse_dates=['date'], index_col='date')
            
            # Plot realized
            ax.plot(results_df.index, results_df['realized_vol'], 
                   label='Realized', linewidth=2, color='black', alpha=0.8, zorder=5)
            
            # Plot forecasts
            for col, config in model_config.items():
                if col in results_df.columns:
                    ax.plot(results_df.index, results_df[col], 
                           label=config['label'],
                           linewidth=1.5,
                           color=config['color'],
                           alpha=0.7)
            
            ax.set_title(f"{ticker}", fontsize=12, fontweight='bold')
            ax.set_xlabel("Date", fontsize=10)
            ax.set_ylabel("Volatility (%)", fontsize=10)
            ax.legend(loc='best', fontsize=8)
            ax.grid(alpha=0.3, linestyle='--', linewidth=0.5)
            ax.tick_params(axis='x', rotation=45)
            
        except FileNotFoundError:
            ax.text(0.5, 0.5, f'{ticker}\nFile not found', 
                   ha='center', va='center', fontsize=12)
            ax.set_title(f"{ticker} - Not Available", fontsize=12)
    
    # Hide extra subplots
    for idx in range(n_tickers, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    
    if save:
        output_file = Path(results_dir) / 'all_tickers_comparison.png'
        plt.savefig(output_file, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"Saved comparison plot to: {output_file}")
    
    plt.show()


def create_metrics_table(tickers, results_dir='results', save=True):
    """
    Create comparison table of metrics across multiple tickers
    
    Parameters
    ----------
    tickers : list of str
        List of ticker symbols
    results_dir : str or Path
        Directory containing forecast CSV files
    save : bool
        Whether to save the table to CSV
        
    Returns
    -------
    pd.DataFrame
        Combined metrics for all tickers
    """
    all_metrics = []
    
    for ticker in tickers:
        try:
            filepath = Path(results_dir) / f'{ticker}_forecasts.csv'
            results_df = pd.read_csv(filepath, parse_dates=['date'], index_col='date')
            
            metrics_df = evaluate_models(results_df, verbose=False)
            metrics_df['ticker'] = ticker
            all_metrics.append(metrics_df)
            
        except FileNotFoundError:
            print(f"⚠️  File not found for {ticker}, skipping...")
        except Exception as e:
            print(f"⚠️  Error processing {ticker}: {e}")
    
    if len(all_metrics) == 0:
        print("No metrics computed.")
        return pd.DataFrame()
    
    combined_metrics = pd.concat(all_metrics, ignore_index=True)
    
    # Reorder columns
    cols = ['ticker', 'model', 'RMSE', 'MAE', 'R2', 'QLIKE', 'Bias', 'n_samples']
    combined_metrics = combined_metrics[cols]
    
    if save:
        output_file = Path(results_dir) / 'all_metrics_comparison.csv'
        combined_metrics.to_csv(output_file, index=False)
        print(f"\nSaved metrics table to: {output_file}")
    
    return combined_metrics


def plot_metrics_comparison(tickers, results_dir='results', metric='RMSE', save=True):
    """
    Bar plot comparing a specific metric across tickers and models
    
    Parameters
    ----------
    tickers : list of str
        List of ticker symbols
    results_dir : str or Path
        Directory containing forecast CSV files
    metric : str
        Metric to compare ('RMSE', 'MAE', 'R2', 'QLIKE', 'Bias')
    save : bool
        Whether to save the plot
    """
    metrics_df = create_metrics_table(tickers, results_dir, save=False)
    
    if metrics_df.empty:
        print("No data to plot.")
        return
    
    # Pivot for plotting
    pivot_df = metrics_df.pivot(index='ticker', columns='model', values=metric)
    
    # Plot
    ax = pivot_df.plot(kind='bar', figsize=(12, 6), width=0.8)
    ax.set_title(f'{metric} Comparison Across Tickers', fontsize=14, fontweight='bold')
    ax.set_xlabel('Ticker', fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    ax.legend(title='Model', fontsize=10)
    ax.grid(alpha=0.3, axis='y')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save:
        output_file = Path(results_dir) / f'{metric}_comparison.png'
        plt.savefig(output_file, dpi=200, bbox_inches='tight')
        print(f"Saved comparison plot to: {output_file}")
    
    plt.show()