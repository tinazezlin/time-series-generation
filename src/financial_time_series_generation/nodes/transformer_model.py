import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from financial_time_series_generation.nodes.STS import load_tickers
import os
import pickle



def preprocess_stock_data(stock_data_dict, filter_tickers = False):

    # Load tickers from the saved file if filtering is enabled
    if filter_tickers:
        tickers_file = "data/05_synthetic_data/tickers.txt"  # Change to tickers.json if needed
        saved_tickers = load_tickers(tickers_file)
        # Filter sliced data to only include saved tickers
        stock_data_dict = {ticker: stock_data for ticker, stock_data in stock_data_dict.items() if ticker in saved_tickers}

    reshaped_data = []

    for stock, data in stock_data_dict.items():
        # Check if data is already a numpy array
        if not isinstance(data, np.ndarray):
            # Remove empty nested lists
            data = [item for item in data if item != [[]]]
            if len(data) < 1:
                continue
            # Convert to NumPy array
            data = np.array(data)

        # Ensure correct shape: (n_samples, 20, 1)
        if data.ndim == 3 and data.shape[1] == 1:
            data = np.squeeze(data, axis=1)  # Remove unnecessary axis

        if data.ndim == 2 and data.shape[1] == 20:
            data = data.reshape(data.shape[0], 20, 1)

        reshaped_data.append(data)

    # Concatenate all reshaped stock data into one final dataset
    if reshaped_data:
        final_data = np.concatenate(reshaped_data, axis=0)
        return final_data
    else:
        return np.array([])  # Return empty array if no valid data remains



def prepare_datasets_from_dicts(real_data, synthetic_data, filter_tickers):
    """
    Prepares train/validation/test sets from real and synthetic data dictionaries.

    Args:
        real_data (dict): Dictionary of real stock data.
        synthetic_data (dict): Dictionary of synthetic stock data.
        filter_tickers: If True, only tickers from the saved file are used.

    Returns:
        dict: Dictionary containing train, val, and test sets for real, synthetic, and mixed datasets.
    """

    # Process real and synthetic data
    X_real = preprocess_stock_data(real_data, filter_tickers)
    X_synthetic = preprocess_stock_data(synthetic_data, filter_tickers)

    # Create target labels
    def create_labels(data):
        return (data[:, -1, 0] > data[:, -2, 0]).astype(int)

    Y_real = create_labels(X_real)
    Y_synthetic = create_labels(X_synthetic)

    # Remove last price from X to avoid leakage
    X_real = X_real[:, :-1, :]
    X_synthetic = X_synthetic[:, :-1, :]

    # Split real data (80/10/10)
    # Split real data into train (80%) and test+val (20%)
    X_train, X_test_val, Y_train, Y_test_val = train_test_split(
        X_real, Y_real, test_size=0.2, random_state=0
    )

    # Further split test+val into test (50%) and validation (50%)
    X_test, X_val, Y_test, Y_val = train_test_split(
        X_test_val, Y_test_val, test_size=0.5, random_state=42, shuffle=True
    )

    np.random.seed(42)

    # Shuffle synthetic data indices
    synthetic_indices = np.random.permutation(len(X_synthetic))

    # Split synthetic data into disjoint training and validation sets
    synt_train_size = len(X_train)
    synt_val_size = len(X_val)
    
    X_synt_train = X_synthetic[synthetic_indices[:synt_train_size]]
    Y_synt_train = Y_synthetic[synthetic_indices[:synt_train_size]]

    X_synt_val = X_synthetic[synthetic_indices[synt_train_size:synt_train_size + synt_val_size]]
    Y_synt_val = Y_synthetic[synthetic_indices[synt_train_size:synt_train_size + synt_val_size]]

    # Create mixed training dataset (half real, half synthetic)
    real_train_sample = np.random.choice(len(X_train), size=len(X_train) // 2, replace=False)
    X_train_real_sampled, Y_train_real_sampled = X_train[real_train_sample], Y_train[real_train_sample]

    synt_train_sample = np.random.choice(len(X_synt_train), size=len(X_train) - len(real_train_sample), replace=False)
    X_train_synt_sampled, Y_train_synt_sampled = X_synt_train[synt_train_sample], Y_synt_train[synt_train_sample]
    
    X_train_combined = np.concatenate([X_train_real_sampled, X_train_synt_sampled], axis=0)
    Y_train_combined = np.concatenate([Y_train_real_sampled, Y_train_synt_sampled], axis=0)
    
    # Create mixed validation dataset (half real, half synthetic)
    real_val_sample = np.random.choice(len(X_val), size=len(X_val) // 2, replace=False)
    X_val_real_sampled, Y_val_real_sampled = X_val[real_val_sample], Y_val[real_val_sample]
    
    synt_val_sample = np.random.choice(len(X_synt_val), size=len(X_val) - len(real_val_sample), replace=False)
    X_val_synt_sampled, Y_val_synt_sampled = X_synt_val[synt_val_sample], Y_synt_val[synt_val_sample]
    
    X_val_combined = np.concatenate([X_val_real_sampled, X_val_synt_sampled], axis=0)
    Y_val_combined = np.concatenate([Y_val_real_sampled, Y_val_synt_sampled], axis=0)
    
    # Shuffle mixed datasets
    shuffle_indices_train = np.random.permutation(len(X_train_combined))
    X_train_combined, Y_train_combined = X_train_combined[shuffle_indices_train], Y_train_combined[shuffle_indices_train]
    
    shuffle_indices_val = np.random.permutation(len(X_val_combined))
    X_val_combined, Y_val_combined = X_val_combined[shuffle_indices_val], Y_val_combined[shuffle_indices_val]


    return (
        X_train, X_val, X_test, Y_train, Y_val, Y_test,  # Real
        X_synt_train, X_synt_val, Y_synt_train, Y_synt_val,  # Synthetic
        X_train_combined, X_val_combined, Y_train_combined, Y_val_combined  # Mixed
    )



# =============== TRANSFORMER MODEL =====================================================


def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0):
    from keras import layers
    # Attention and Normalization
    x = layers.MultiHeadAttention(
        key_dim=head_size, num_heads=num_heads, dropout=dropout
    )(inputs, inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    # Feed Forward Part
    x = layers.Conv1D(filters=ff_dim, kernel_size=1, activation="relu")(res)
    x = layers.Dropout(dropout)(x)
    x = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    return x + res


def build_model(
    input_shape,
    head_size,
    num_heads,
    ff_dim,
    num_transformer_blocks,
    mlp_units,
    dropout=0,
    mlp_dropout=0,
):
    import keras
    from keras import layers
    inputs = keras.Input(shape=input_shape)
    x = inputs
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout)

    x = layers.GlobalAveragePooling1D(data_format="channels_last")(x)
    for dim in mlp_units:
        x = layers.Dense(dim, activation="relu")(x)
        x = layers.Dropout(mlp_dropout)(x)
    outputs = layers.Dense(2, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def normalize_data(X_train, X_val, X_test = None):
    """
    Normalizes training data and applies the same transformation to validation and test sets.

    Args:
        X_train (np.ndarray): Training features.
        X_val (np.ndarray): Validation features.
        X_test (np.ndarray): Test features.

    Returns:
        tuple: (Normalized X_train, X_val, X_test, fitted scaler)
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # Fit only on training data
    X_train = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    
    # Transform validation and test sets using the same scaler
    X_val = scaler.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)

    if X_test is not None:

        X_test = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

        return X_train, X_val, X_test, scaler
    
    return X_train, X_val, scaler


def train_and_evaluate_model(X_train, y_train, X_val, y_val, X_test, y_test):
    """
    Train and evaluate a model using provided data for training, validation, and testing.
    
    Args:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels.
        X_val (np.ndarray): Validation features.
        y_val (np.ndarray): Validation labels.
        X_test (np.ndarray): Test features.
        y_test (np.ndarray): Test labels.

    Returns:
        float: Test accuracy after training and evaluation.
    """
    import keras
    # (19,1)
    input_shape = X_train.shape[1:]

    # Compile the model
    model = build_model(input_shape=input_shape, head_size=64, num_heads=2,
                        ff_dim=64, num_transformer_blocks=2, mlp_units=[64], mlp_dropout=0.3, dropout=0.2)
    
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        metrics=["sparse_categorical_accuracy"],
    )
    # Define callbacks
    callbacks = [keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)]
    
    # Train the model
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=150, batch_size=64, 
              callbacks=callbacks, verbose=1)

    # Evaluate the model on the test set
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
    print(f"Test Accuracy: {test_acc:.4f}")
    
    return test_acc



def train_transformer(real_data, synthetic_data, filter_tickers: bool = False, real_results_saved=False):
    """
    Full pipeline: prepares datasets, normalizes them, trains and evaluates the model.

    Args:
        real_data (dict): Dictionary of real stock data.
        synthetic_data (dict): Dictionary of synthetic stock data.
        filter_tickers: If True, only tickers from the saved file are used.
        real_results_saved (bool): Whether real data results are already saved, skip if True.

    Returns:
        float: Test accuracy after training and evaluation.
    """

    results_path = "data/07_model_output/real_results_transformer.pkl"

    # Step 1: Prepare datasets
    (
        X_train, X_val, X_test, Y_train, Y_val, Y_test,  
        X_synt_train, X_synt_val, Y_synt_train, Y_synt_val,  
        X_train_combined, X_val_combined, Y_train_combined, Y_val_combined ) = prepare_datasets_from_dicts(
        real_data, synthetic_data, filter_tickers
    )

    # Step 2: Normalize the data (fit scaler on training data only)
    X_train, X_val, X_test, scaler_real = normalize_data(X_train, X_val, X_test)
    X_synt_train, X_synt_val, scaler_synt = normalize_data(X_synt_train, X_synt_val)  
    X_train_combined, X_val_combined, scaler_combined = normalize_data(X_train_combined, X_val_combined)

    # Step 3: Train and evaluate models
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(results_path), exist_ok=True)

    # Check if real results exist before trying to load
    if real_results_saved and os.path.exists(results_path):
        with open(results_path, 'rb') as f:
            test_acc_real = pickle.load(f)

    else:
        # Train on real data
        test_acc_real = train_and_evaluate_model(X_train, Y_train, X_val, Y_val, X_test, Y_test)
        # Save real data results
        with open(results_path, 'wb') as f:
            pickle.dump(test_acc_real, f)

    test_acc_synt = train_and_evaluate_model(X_synt_train, Y_synt_train, X_synt_val, Y_synt_val, X_test, Y_test)
    test_acc_combined = train_and_evaluate_model(X_train_combined, Y_train_combined, X_val_combined, Y_val_combined, X_test, Y_test)


    return {
        "test_acc_real": test_acc_real,
        "test_acc_synt": test_acc_synt,
        "test_acc_combined": test_acc_combined
    }
