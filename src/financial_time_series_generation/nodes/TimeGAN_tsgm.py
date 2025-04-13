import time
import tsgm
import numpy as np
import pandas as pd
from kedro.io import DataCatalog
from kedro.pipeline import node
from sklearn.preprocessing import MinMaxScaler

# Function to safely evaluate the string, with NaN handling
def safe_eval(x):
    try:
        return eval(x, {"nan": np.nan})
    except Exception as e:
        print(f"Error evaluating: {x}, {e}")
        return x  # Return the original value if there's an error

def generate_synthetic_timegan(sliced_data: pd.DataFrame) -> np.ndarray:
    """
    Generate synthetic time series using TimeGAN from sliced_data.
    """
    sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'])


    # Apply the safe_eval function to all columns
    for column in sliced_data.columns:
        # Only apply it to columns that contain strings (skip numeric columns)
        sliced_data[column] = sliced_data[column].apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
    
    # Ensure data is in expected format
    array_of_arrays = np.array(sliced_data.values.flatten().tolist())

    # Remove windows containing NaN values
    valid_windows = []
    for window in array_of_arrays:
        if not np.any(np.isnan(window)):  # Check if any NaN is present in the window
            valid_windows.append(window)

    # Convert the valid windows back to a numpy array and reshape
    valid_windows = np.array(valid_windows)
    windows = np.expand_dims(valid_windows, axis=-1)
    
    """ scaler = tsgm.utils.TSFeatureWiseScaler()
    scaled_windows = scaler.fit_transform(windows) """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_windows = scaler.fit_transform(windows.reshape(-1, 1)).reshape(windows.shape)
    
    # Define TimeGAN model
    seq_len = scaled_windows.shape[1]  # Assume time dimension from data
    model = tsgm.models.timeGAN.TimeGAN(
        seq_len=seq_len,
        module="gru",
        hidden_dim=24,
        n_features=1,  # Assuming one feature per time series
        n_layers=3,
        batch_size=128,
        gamma=1.0,
    )
    
    model.compile()
    
    # Train model
    start = time.time()
    #model.fit(data=scaled_windows, epochs=10000)
    model.fit(data=scaled_windows, epochs=5000, early_stopping=True)
    end = time.time()
    print("Elapsed time:", (end - start) / 60, "min")
    
    # Generate synthetic data
    synthetic_data = model.generate(n_samples=len(windows))
    #synthetic_data_original_scale = scaler.inverse_transform(synthetic_data.reshape(-1, 1)).reshape(synthetic_data.shape)
    synthetic_data_original_scale = scaler.inverse_transform(synthetic_data.reshape(-1, 1)).reshape(synthetic_data.shape)

    
    # Save synthetic data directly as .npy file
    np.save("data/05_synthetic_data/timegan_synthetic_data_20_new.npy", synthetic_data_original_scale)


