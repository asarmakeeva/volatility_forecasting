"""to run  python diagnose_data.py --data ../data/SPY.csv"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse

def diagnose_data(filepath):
    """
    Comprehensive data quality diagnostics for financial time series
    """
    ticker = filepath.split('/')[-1].replace('.csv', '')
    
    print(f"\n{'='*70}")
    print(f"DATA DIAGNOSTICS: {ticker}")
    print(f"{'='*70}")
    
    # Load data
    df = pd.read_csv(filepath, parse_dates=['date'], index_col='date')
    
    # Basic info
    print(f"\n📊 BASIC INFO:")
    print(f"   Total rows: {len(df)}")
    print(f"   Date range: {df.index[0].date()} to {df.index[-1].date()}")
    print(f"   Columns: {list(df.columns)}")
    
    # Missing data
    print(f"\n❌ MISSING DATA:")
    for col in df.columns:
        n_missing = df[col].isna().sum()
        pct_missing = 100 * n_missing / len(df)
        if n_missing > 0:
            print(f"   {col:20s}: {n_missing:5d} ({pct_missing:.2f}%)")
    
    # # Check for gaps in dates
    # date_diffs = df.index.to_series().diff()
    # gaps = date_diffs[date_diffs > pd.Timedelta(days=3)]
    # if len(gaps) > 0:
    #     print(f"\n📅 DATE GAPS (>3 days):")
    #     for date, gap in gaps.items():
    #         print(f"   {date.date()}: {gap.days} days gap")
    
    # Calculate returns
    df['returns'] = df['close'].pct_change() * 100
    
    # Returns analysis
    print(f"\n📈 RETURNS ANALYSIS:")
    print(f"   Mean: {df['returns'].mean():.4f}%")
    print(f"   Std:  {df['returns'].std():.4f}%")
    print(f"   Min:  {df['returns'].min():.4f}%")
    print(f"   Max:  {df['returns'].max():.4f}%")
    print(f"   Skew: {df['returns'].skew():.4f}")
    print(f"   Kurt: {df['returns'].kurtosis():.4f}")
    
    # Extreme returns
    extreme_threshold = 10  # 10%
    extreme_returns = df[abs(df['returns']) > extreme_threshold]
    if len(extreme_returns) > 0:
        print(f"\n⚠️  EXTREME RETURNS (>±{extreme_threshold}%):")
        for date, row in extreme_returns.iterrows():
            print(f"   {date.date()}: {row['returns']:+.2f}% (close: ${row['close']:.2f})")
    
    # Infinity/NaN check
    print(f"\n🔢 NUMERIC ISSUES:")
    print(f"   NaN in returns: {df['returns'].isna().sum()}")
    print(f"   Inf in returns: {np.isinf(df['returns']).sum()}")
    
    # Zero/negative prices
    for col in ['open', 'high', 'low', 'close']:
        n_zero = (df[col] <= 0).sum()
        if n_zero > 0:
            print(f"   Zero/negative {col}: {n_zero}")
    
    # Volume analysis
    print(f"\n📦 VOLUME ANALYSIS:")
    print(f"   Mean volume: {df['volume'].mean():,.0f}")
    print(f"   Zero volume days: {(df['volume'] == 0).sum()}")
    print(f"   Min volume: {df['volume'].min():,.0f}")
    print(f"   Max volume: {df['volume'].max():,.0f}")
    
    # Realized volatility
    df['realized_vol'] = df['returns'].rolling(20).std()
    print(f"\n📊 REALIZED VOLATILITY (20-day):")
    print(f"   Mean: {df['realized_vol'].mean():.4f}%")
    print(f"   Min:  {df['realized_vol'].min():.4f}%")
    print(f"   Max:  {df['realized_vol'].max():.4f}%")
    
    # Prepare features
    df['returns_squared'] = df['returns'] ** 2
    df['abs_returns'] = df['returns'].abs()
    df['volume_change'] = df['volume'].pct_change()
    df['high_low_range'] = (df['high'] - df['low']) / df['close']
    df['close_open_range'] = (df['close'] - df['open']) / df['open']
    
    # Check feature quality
    print(f"\n🔧 FEATURE QUALITY:")
    features = ['returns', 'returns_squared', 'abs_returns', 'volume_change', 
                'high_low_range', 'close_open_range', 'realized_vol']
    
    for feat in features:
        if feat in df.columns:
            n_nan = df[feat].isna().sum()
            n_inf = np.isinf(df[feat]).sum()
            if n_nan > 0 or n_inf > 0:
                print(f"   {feat:20s}: NaN={n_nan}, Inf={n_inf}")
    
    # Visualization
    print(f"\n📈 GENERATING PLOTS...")
    
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle(f'{ticker} Data Diagnostics', fontsize=16)
    
    # Price
    axes[0, 0].plot(df.index, df['close'], linewidth=0.8)
    axes[0, 0].set_title('Close Price')
    axes[0, 0].set_ylabel('Price')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Returns
    axes[0, 1].plot(df.index, df['returns'], linewidth=0.5, alpha=0.7)
    axes[0, 1].axhline(0, color='red', linestyle='--', linewidth=1)
    axes[0, 1].set_title('Daily Returns')
    axes[0, 1].set_ylabel('Returns (%)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Returns histogram
    axes[1, 0].hist(df['returns'].dropna(), bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].set_title('Returns Distribution')
    axes[1, 0].set_xlabel('Returns (%)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].axvline(0, color='red', linestyle='--', linewidth=1)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Realized volatility
    axes[1, 1].plot(df.index, df['realized_vol'], linewidth=0.8, color='orange')
    axes[1, 1].set_title('Realized Volatility (20-day)')
    axes[1, 1].set_ylabel('Volatility (%)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Volume
    axes[2, 0].plot(df.index, df['volume'], linewidth=0.5, alpha=0.7, color='green')
    axes[2, 0].set_title('Volume')
    axes[2, 0].set_ylabel('Volume')
    axes[2, 0].grid(True, alpha=0.3)
    
    # QQ plot for returns normality
    from scipy import stats
    stats.probplot(df['returns'].dropna(), dist="norm", plot=axes[2, 1])
    axes[2, 1].set_title('Q-Q Plot (Returns vs Normal)')
    axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_file = f'figs/diagnostics_{ticker}.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"   Saved plot to: {output_file}")
    
    # Summary recommendation
    print(f"\n💡 RECOMMENDATIONS:")
    
    issues = []
    
    if len(extreme_returns) > 5:
        issues.append(f"   ⚠️  {len(extreme_returns)} extreme returns detected - consider capping at ±10%")
    
    if (df['volume'] == 0).sum() > 10:
        issues.append(f"   ⚠️  Many zero volume days - forward fill volume")
    
    if len(gaps) > 0:
        issues.append(f"   ⚠️  {len(gaps)} date gaps detected - check for data quality")
    
    if df['realized_vol'].max() > 50:
        issues.append(f"   ⚠️  Very high volatility ({df['realized_vol'].max():.1f}%) - LSTM may struggle")
    
    if np.isinf(df['returns']).sum() > 0 or np.isinf(df['volume_change']).sum() > 0:
        issues.append(f"   ⚠️  Infinity values detected - use robust preprocessing")
    
    if len(issues) == 0:
        print(f"   ✅ Data looks clean!")
    else:
        for issue in issues:
            print(issue)
    
    print(f"\n{'='*70}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Diagnose financial time series data quality')
    parser.add_argument('--data', type=str, required=True, help='Path to CSV file')
    args = parser.parse_args()
    
    diagnose_data(args.data)