import numpy as np
import pandas as pd
from scipy.stats import linregress, kurtosis, skew
from scipy.signal import find_peaks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import minmax_scale
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score as ras
import pickle
from financial_time_series_generation.nodes.STS import load_tickers
import os

# =================== FEATURES ===================================

def prepare_data(data):
    """
    Normalizes the data format so that every price is a number and each stock's 
    price history is a flat list of numbers.

    Handles input in various formats including:
    - lists of nested lists
    - numpy arrays with shapes (n, window_size, 1) or (n, 1, window_size)

    Returns:
    - A dictionary where keys are stock tickers and values are lists of windows 
      of time series prices (as lists of floats).
    """
    all_stocks_data = {}

    for ticker, price_windows in data.items():
        stock_data = []

        for price_list in price_windows:
            # Case: NumPy array
            if isinstance(price_list, np.ndarray):
                if price_list.ndim == 1:
                    # shape (window_size,) — a genuine flat 1D array (e.g.
                    # DiffusionTS's per-window synthetic output). Previously
                    # unhandled: only ndim==2 reached any numpy branch below,
                    # so a real 1D array fell through to the final
                    # "else: raise ValueError(Unsupported numpy shape ...)"
                    # (the comment on the ndim==2 fallback below is misleading —
                    # it's inside the ndim==2 branch and never fires for
                    # actual 1D arrays).
                    flat_window = price_list.tolist()
                elif price_list.ndim == 2:
                    if price_list.shape[0] == 1:
                        # shape (1, window_size)
                        flat_window = price_list.flatten().tolist()
                    elif price_list.shape[1] == 1:
                        # shape (window_size, 1)
                        flat_window = price_list.flatten().tolist()
                    else:
                        # shape (window_size,) — already flat
                        flat_window = price_list.tolist()
                else:
                    raise ValueError(f"Unsupported numpy shape {price_list.shape} for ticker {ticker}")
            # Case: list of lists (from earlier format)
            elif isinstance(price_list, list):
                if isinstance(price_list[0], list):
                    # Check if it's [[val], [val], ...]
                    if len(price_list[0]) == 1:
                        flat_window = [x[0] for x in price_list]
                    else:
                        flat_window = price_list[0] if len(price_list) == 1 else price_list
                else:
                    # Already a flat list
                    flat_window = price_list
            else:
                raise ValueError(f"Unsupported data type for {ticker}: {type(price_list)}")

            stock_data.append(flat_window)

        all_stocks_data[ticker] = stock_data

    return all_stocks_data



def linear_trend(series):
    x = range(len(series))
    slope, _, _, _, _ = linregress(x, series)
    return slope

def polynomial_trend(series, degree=2):
    norm_series = minmax_scale(series)
    x = np.arange(len(norm_series))
    coeffs = np.polyfit(x, norm_series, degree)
    return coeffs

def rsi(series):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).mean()
    loss = (-delta.where(delta < 0, 0)).mean()
    rs = gain / loss if loss != 0 else np.inf
    return 100 - (100 / (1 + rs))

def average_change(series):
    norm_series = minmax_scale(series)
    return np.mean(np.abs(np.diff(norm_series)))

def peak_to_peak_distance(series):
    peaks, _ = find_peaks(series)
    if len(peaks) > 1:
        return np.mean(np.diff(peaks))
    return 0

def slope_last_n(series, n=5):
    if len(series) < n:
        return np.nan
    recent_points = series[-n:]
    x = range(len(recent_points))
    slope, _, _, _, _ = linregress(x, recent_points)
    return slope

def make_features(data: dict, filter_tickers: int = None) -> pd.DataFrame:
    """
    Generate features for time series data. This is designed to be used as a Kedro node.
    
    Args:
        data: A dictionary where keys are stock tickers and values are lists of windows of time series prices.
        filter: If True, only tickers from the saved file are used.
    
    Returns:
        A DataFrame containing all the features generated for each stock.
    """

    # Load tickers from the saved file if filtering is enabled

    if filter_tickers:
        if filter_tickers == 250:
            tickers_file = "data/05_synthetic_data/tickers.txt"  # Change to tickers.json if needed
        else:
            tickers_file = "data/05_synthetic_data/tickers_160.txt"  # Change to tickers.json if needed
        saved_tickers = load_tickers(tickers_file)
        # Filter sliced data to only include saved tickers
        data = {ticker: stock_data for ticker, stock_data in data.items() if ticker in saved_tickers}


    # Prepare the data (convert the dictionary into a list of windows)
    prepared_data = prepare_data(data)

    all_features = []
    for ticker, stock_data in prepared_data.items():  # Loop over tickers
        for window in stock_data:
            if len(window) < 20:
                continue  # Skip incomplete windows
            # Skip windows containing NaNs (e.g. pre-listing placeholder windows for
            # tickers whose history starts after the global start date). Feeding these
            # to the feature stats produces "All-NaN slice" warnings and NaN feature rows.
            if np.isnan(np.asarray(window, dtype=float)).any():
                continue
            # Create a DataFrame from each window (20 time steps per window)
            df = pd.DataFrame([window], columns=[f'Value_{i+1}' for i in range(len(window))])

            # Feature engineering
            df['Target'] = (df['Value_20'] > df['Value_19']).astype(int)
            #df['Kurtosis'] = df.iloc[:, :19].apply(kurtosis, axis=1)
            #df['Skewness'] = df.iloc[:, :19].apply(skew, axis=1)
            df['Linear_trend'] = df.apply(linear_trend, axis=1)

            # Polynomial trend features
            degree = 2
            trend_features = df.iloc[:, :19].apply(lambda row: polynomial_trend(row.values, degree), axis=1)
            for i in range(degree + 1):
                df[f'PolyTrend_Coeff_{i}'] = trend_features.apply(lambda coeffs: coeffs[i])

            # Additional technical features
            df['RSI'] = df.iloc[:, :19].apply(rsi, axis=1)
            #df['RSI_5'] = df.iloc[:, 14:19].apply(rsi, axis=1)
            df['Avg_change'] = df.iloc[:, :19].apply(average_change, axis=1)
            df['Peaks'] = df.iloc[:, :19].apply(lambda row: len(find_peaks(row.values)[0]), axis=1)
            df['Troughs'] = df.iloc[:, :19].apply(lambda row: len(find_peaks(-row.values)[0]), axis=1)
            df['Peak_to_Peak_Distance'] = df.iloc[:, :19].apply(peak_to_peak_distance, axis=1)
            df['Slope_Last_5'] = df.iloc[:, :19].apply(lambda row: slope_last_n(row.values, n=5), axis=1)

            #df['Lag_1'] = df['Value_19']
            #df['Lag_2'] = df['Value_18']

            df['Mean'] = df.iloc[:, :19].mean(axis=1)
            df['Variance'] =df.iloc[:, :19].var(axis = 1)

            # Assign the ticker to the 'Stock_Ticker' column
            #df['Stock_Ticker'] = ticker

            all_features.append(df)
    
    # Combine all features into a single DataFrame
    return pd.concat(all_features, ignore_index=True)


def make_features_60(data: dict, filter_tickers: int = None) -> pd.DataFrame:
    """
    Generate features for time series data. This is designed to be used as a Kedro node.
    
    Args:
        data: A dictionary where keys are stock tickers and values are lists of windows of time series prices.
        filter: If True, only tickers from the saved file are used.
    
    Returns:
        A DataFrame containing all the features generated for each stock.
    """

    # Load tickers from the saved file if filtering is enabled

    if filter_tickers:
        if filter_tickers == 250:
            tickers_file = "data/05_synthetic_data/tickers.txt"  # Change to tickers.json if needed
        else:
            tickers_file = "data/05_synthetic_data/tickers_160.txt"  # Change to tickers.json if needed
        saved_tickers = load_tickers(tickers_file)
        # Filter sliced data to only include saved tickers
        data = {ticker: stock_data for ticker, stock_data in data.items() if ticker in saved_tickers}


    # Prepare the data (convert the dictionary into a list of windows)
    prepared_data = prepare_data(data)

    all_features = []
    for ticker, stock_data in prepared_data.items():  # Loop over tickers
        for window in stock_data:
            if len(window) < 60:
                continue  # Skip incomplete windows
            # Skip windows containing NaNs (pre-listing placeholder windows).
            if np.isnan(np.asarray(window, dtype=float)).any():
                continue
            # Create a DataFrame from each window (60 time steps per window)
            df = pd.DataFrame([window], columns=[f'Value_{i+1}' for i in range(len(window))])

            # Feature engineering
            df['Target'] = (df['Value_60'] > df['Value_59']).astype(int)
            df['Linear_trend'] = df.apply(linear_trend, axis=1)

            # Polynomial trend features
            degree = 2
            trend_features = df.iloc[:, :59].apply(lambda row: polynomial_trend(row.values, degree), axis=1)
            for i in range(degree + 1):
                df[f'PolyTrend_Coeff_{i}'] = trend_features.apply(lambda coeffs: coeffs[i])

            # Additional technical features
            df['RSI'] = df.iloc[:, :59].apply(rsi, axis=1)
            
            df['Avg_change'] = df.iloc[:, :59].apply(average_change, axis=1)
            df['Peaks'] = df.iloc[:, :59].apply(lambda row: len(find_peaks(row.values)[0]), axis=1)
            df['Troughs'] = df.iloc[:, :59].apply(lambda row: len(find_peaks(-row.values)[0]), axis=1)
            df['Peak_to_Peak_Distance'] = df.iloc[:, :59].apply(peak_to_peak_distance, axis=1)
            df['Slope_Last_5'] = df.iloc[:, :59].apply(lambda row: slope_last_n(row.values, n=5), axis=1)

            df['Mean'] = df.iloc[:, :59].mean(axis=1)
            df['Variance'] =df.iloc[:, :59].var(axis = 1)

            # Assign the ticker to the 'Stock_Ticker' column
            #df['Stock_Ticker'] = ticker

            all_features.append(df)
    
    # Combine all features into a single DataFrame
    return pd.concat(all_features, ignore_index=True)


# =================================== TRAIN / VAL / TEST SPLIT ============================================================

from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import pandas as pd

def split_datasets(real_df, synthetic_df, seed: int = 0):
    """
    Args:
        seed: base seed for all splits/resampling below. seed=0 (the default)
            reproduces the exact original hardcoded behavior (random_state=0
            for the train/test-val split, random_state=42 for the test/val
            split and the synthetic resampling), so existing single-run
            callers/results are unaffected. Pass seed=1..N-1 for the
            multi-seed CatBoost CI runner (train_catboost_multiseed below).
    """
    # Prepare features and target for real data
    X_real = real_df.drop(columns=['Value_20', 'Target'])
    Y_real = real_df['Target']

     # Split real data into train (80%) and test+val (20%)
    X_train, X_test_val, Y_train, Y_test_val = train_test_split(
        X_real, Y_real, test_size=0.2, random_state=seed
    )

    # Further split test+val into test (50%) and validation (50%)
    X_test, X_val, Y_test, Y_val = train_test_split(
        X_test_val, Y_test_val, test_size=0.5, random_state=seed + 42, shuffle=True
    )

    # Prepare synthetic data
    X_synt = synthetic_df.drop(columns=['Value_20', 'Target'])
    Y_synt = synthetic_df['Target']

    np.random.seed(seed + 42)

    # Match the synthetic train/val sizes to the real splits so the
    # synthetic-only and mixed comparisons are size-consistent.
    synt_train_size = len(X_train)
    synt_val_size = len(X_val)
    n_synt = len(X_synt)

    if n_synt >= synt_train_size + synt_val_size:
        # Enough synthetic samples: disjoint train/val slices (original behavior).
        synthetic_indices = np.random.permutation(n_synt)
        train_sel = synthetic_indices[:synt_train_size]
        val_sel = synthetic_indices[synt_train_size:synt_train_size + synt_val_size]
    else:
        # Synthetic set smaller than the requested splits (e.g. the multigraph
        # method yields one reconstruction per ticker, far fewer than the number
        # of real windows). Sample with replacement so synthetic train/val keep
        # the same sizes as the real splits instead of producing an empty slice.
        print(
            f"[catboost] synthetic samples ({n_synt}) < train+val "
            f"({synt_train_size + synt_val_size}); sampling synthetic with replacement."
        )
        train_sel = np.random.choice(n_synt, size=synt_train_size, replace=True)
        val_sel = np.random.choice(n_synt, size=synt_val_size, replace=True)

    X_synt_train = X_synt.iloc[train_sel]
    Y_synt_train = Y_synt.iloc[train_sel]

    X_synt_val = X_synt.iloc[val_sel]
    Y_synt_val = Y_synt.iloc[val_sel]

    # Create mixed training dataset (half real, half synthetic)
    real_train_sample = np.random.choice(len(X_train), size=len(X_train) // 2, replace=False)
    X_train_real_sampled, Y_train_real_sampled = X_train.iloc[real_train_sample], Y_train.iloc[real_train_sample]

    synt_train_sample = np.random.choice(len(X_synt_train), size=len(X_train) - len(real_train_sample), replace=False)
    X_train_synt_sampled, Y_train_synt_sampled = X_synt_train.iloc[synt_train_sample], Y_synt_train.iloc[synt_train_sample]

    X_train_combined = np.concatenate([X_train_real_sampled, X_train_synt_sampled], axis=0)
    Y_train_combined = np.concatenate([Y_train_real_sampled, Y_train_synt_sampled], axis=0)

    # Create mixed validation dataset (half real, half synthetic)
    real_val_sample = np.random.choice(len(X_val), size=len(X_val) // 2, replace=False)
    X_val_real_sampled, Y_val_real_sampled = X_val.iloc[real_val_sample], Y_val.iloc[real_val_sample]

    synt_val_sample = np.random.choice(len(X_synt_val), size=len(X_val) - len(real_val_sample), replace=False)
    X_val_synt_sampled, Y_val_synt_sampled = X_synt_val.iloc[synt_val_sample], Y_synt_val.iloc[synt_val_sample]

    X_val_combined = np.concatenate([X_val_real_sampled, X_val_synt_sampled], axis=0)
    Y_val_combined = np.concatenate([Y_val_real_sampled, Y_val_synt_sampled], axis=0)

    # Shuffle mixed datasets
    shuffle_indices_train = np.random.permutation(len(X_train_combined))
    X_train_combined, Y_train_combined = X_train_combined[shuffle_indices_train], Y_train_combined[shuffle_indices_train]

    shuffle_indices_val = np.random.permutation(len(X_val_combined))
    X_val_combined, Y_val_combined = X_val_combined[shuffle_indices_val], Y_val_combined[shuffle_indices_val]

    return (
        X_train, X_val, X_test, Y_train, Y_val, Y_test,  # Real
        X_synt_train, Y_synt_train, X_synt_val, Y_synt_val,  # Synthetic
        X_train_combined, Y_train_combined, X_val_combined, Y_val_combined  # Mixed
    )


# ======================== CLASSIFICATIONS ====================================================================

def CatBoost(X_train, X_val, X_test, Y_train, Y_val, Y_test, seed: int = 42):
    """
    Trains a CatBoost model and computes ROC-AUC scores.

    Parameters:
        X_train, X_val, X_test (pd.DataFrame): Features for training, validation, and test sets.
        Y_train, Y_val, Y_test (pd.Series): Target values for training, validation, and test sets.
        seed (int): CatBoost random_seed. Defaults to 42 (matches the paper's disclosed
            "random state = 42"), so existing single-run callers are unaffected.
            train_catboost_multiseed passes a different seed per run.

    Returns:
        tuple: ROC-AUC scores for training, validation, and test sets.
    """
    # Initialize CatBoostClassifier
    #model = CatBoostClassifier(
    #    verbose=100,
    #    iterations=1000,
    #    loss_function='Logloss',
    #    early_stopping_rounds=50,
    #    custom_metric=['AUC']
    #)

    model = CatBoostClassifier(
        #depth=6,
        depth = 5,
        early_stopping_rounds=100,
        #iterations=3000,
        #iterations=6000,
        iterations=1000,  # matches the "iterations = 1000" disclosed in the paper (Sec. 5.2);
                           # early_stopping_rounds=100 + use_best_model=True below still apply,
                           # so training can stop before 1000 rounds if the val AUC plateaus.
        #l2_leaf_reg=3,
        l2_leaf_reg=5,
        #learning_rate=0.05,
        learning_rate=0.04,
        loss_function='Logloss',
        custom_metric=['AUC'],
        random_seed=seed,
        verbose=100
    )

    # Fit the model with train and validation sets
    model.fit(
        X_train, Y_train,
        eval_set=[(X_val, Y_val)],
        use_best_model=True
    )

    # Make predictions
   # y_train_pred = model.predict(X_train)
   # y_val_pred = model.predict(X_val)
   # y_test_pred = model.predict(X_test)

    y_train_pred_proba = model.predict_proba(X_train)[:, 1]
    y_val_pred_proba = model.predict_proba(X_val)[:, 1]
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]

    # Compute ROC-AUC scores
    train_ROC_AUC = ras(Y_train, y_train_pred_proba)
    val_ROC_AUC = ras(Y_val, y_val_pred_proba)
    test_ROC_AUC = ras(Y_test, y_test_pred_proba)

    # Print ROC-AUC scores
    print("Training ROC-AUC: ", train_ROC_AUC)
    print("Validation ROC-AUC: ", val_ROC_AUC)
    print("Test ROC-AUC: ", test_ROC_AUC)

    return round(train_ROC_AUC,5), round(val_ROC_AUC,5), round(test_ROC_AUC,5)


def train_catboost(real_df, synthetic_df, results_path, real_results_saved=False):
    """
    Trains CatBoost models on real, synthetic, and mixed datasets using pre-split data.

    Parameters:
        real_df (pd.DataFrame): Real dataset containing features and 'Target' column.
        synthetic_df (pd.DataFrame): Synthetic dataset containing features and 'Target' column.
        real_results_saved (bool): Whether real data results are already saved, skip if True.

    Returns:
        dict: ROC-AUC scores for each dataset type (real, synthetic, mixed).
    """
    
    #results_path = "data/07_model_output/real_results.pkl"
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    X_train, X_val, X_test, Y_train, Y_val, Y_test, X_train_synt, Y_train_synt,  X_synt_val, Y_synt_val, X_train_combined, Y_train_combined,X_val_combined, Y_val_combined = split_datasets(real_df, synthetic_df)


    # Check if real results exist before trying to load
    if real_results_saved and os.path.exists(results_path):
        print('Real results saved')
        with open(results_path, 'rb') as f:
            real_results = pickle.load(f)
    else:
        # Train on real data
        #X_train, X_val, X_test, Y_train, Y_val, Y_test, X_train_synt, Y_train_synt,  X_synt_val, Y_synt_val, X_train_combined, Y_train_combined,X_val_combined, Y_val_combined = split_datasets(real_df, synthetic_df)
        real_results = CatBoost(X_train, X_val, X_test, Y_train, Y_val, Y_test)

        # Save real data results
        with open(results_path, 'wb') as f:
            pickle.dump(real_results, f)

    # Train on synthetic and mixed data
    synthetic_results = CatBoost(X_train_synt, X_synt_val, X_test, Y_train_synt, Y_synt_val, Y_test)
    mixed_results = CatBoost(X_train_combined, X_val_combined, X_test, Y_train_combined, Y_val_combined, Y_test)

    # Return results
    return {
        "real": real_results,
        "synthetic": synthetic_results,
        "mixed": mixed_results
    }


def train_catboost_multiseed(real_df, synthetic_df, results_path, n_seeds: int = 5):
    """
    Multi-seed counterpart to train_catboost(): repeats the full split+fit
    procedure `n_seeds` times (seed=0..n_seeds-1, each seed re-splits AND
    re-fits, matching analysis_metrics_comprehensive.py's methodology) and
    reports mean/std/95% CI on train/val/test ROC-AUC for real, synthetic,
    and mixed datasets.

    Does NOT touch `results_path` used by the single-run train_catboost() /
    the original Kedro catboost_classification pipeline -- pass a distinct
    path (e.g. results_path="data/07_model_output_multiseed/<method>.pkl")
    so existing single-run results backing the current paper tables are
    left untouched.

    Returns:
        dict: {
          "real": {"runs": [(train,val,test), ...], "test_auc_mean": .., "test_auc_std": .., "test_auc_ci95": (lo, hi)},
          "synthetic": {...}, "mixed": {...}
        }
    """
    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    per_split_runs = {"real": [], "synthetic": [], "mixed": []}

    for seed in range(n_seeds):
        (X_train, X_val, X_test, Y_train, Y_val, Y_test,
         X_train_synt, Y_train_synt, X_synt_val, Y_synt_val,
         X_train_combined, Y_train_combined, X_val_combined, Y_val_combined) = split_datasets(
            real_df, synthetic_df, seed=seed
        )

        cb_seed = seed + 42  # keep seed=0 -> CatBoost seed 42, matching the single-run default
        print(f"\n[multiseed] seed {seed} (CatBoost random_seed={cb_seed})")

        real_res = CatBoost(X_train, X_val, X_test, Y_train, Y_val, Y_test, seed=cb_seed)
        synth_res = CatBoost(X_train_synt, X_synt_val, X_test, Y_train_synt, Y_synt_val, Y_test, seed=cb_seed)
        mixed_res = CatBoost(X_train_combined, X_val_combined, X_test, Y_train_combined, Y_val_combined, Y_test, seed=cb_seed)

        per_split_runs["real"].append(real_res)
        per_split_runs["synthetic"].append(synth_res)
        per_split_runs["mixed"].append(mixed_res)

    summary = {}
    for split, runs in per_split_runs.items():
        test_aucs = np.array([r[2] for r in runs])  # (train, val, test) -> test
        mean, std = float(test_aucs.mean()), float(test_aucs.std(ddof=1)) if len(test_aucs) > 1 else 0.0
        ci = 1.96 * std / np.sqrt(len(test_aucs))
        summary[split] = {
            "runs": runs,
            "test_auc_mean": round(mean, 5),
            "test_auc_std": round(std, 5),
            "test_auc_ci95": (round(mean - ci, 5), round(mean + ci, 5)),
        }
        print(f"[multiseed] {split:10s} test AUC = {mean:.5f} +/- {std:.5f} "
              f"(95% CI [{mean-ci:.5f}, {mean+ci:.5f}], n={len(test_aucs)})")

    with open(results_path, 'wb') as f:
        pickle.dump(summary, f)
    print(f"\n[multiseed] Saved to {results_path}")

    return summary

