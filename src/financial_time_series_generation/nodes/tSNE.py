import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval

import pickle
import numpy as np

# For new timegan approach
#from metrics.viualisation_matrics import visualisation

from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def plot_tsne_scatter(X_real, X_synth, save_path, perplexity=10):
    """
    Custom t-SNE scatter plot with transparency-based blending.
    """
    # Flatten time series for t-SNE
    X_real_flat = X_real.reshape(X_real.shape[0], -1)
    X_synth_flat = X_synth.reshape(X_synth.shape[0], -1)

    X = np.concatenate([X_real_flat, X_synth_flat])
    labels = np.array(["real"] * len(X_real_flat) + ["synth"] * len(X_synth_flat))

    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    X_embedded = tsne.fit_transform(X)

    # Scatter
    plt.figure(figsize=(6, 5))
    plt.scatter(
        X_embedded[labels == "real", 0],
        X_embedded[labels == "real", 1],
        color="blue",
        alpha=0.4,
        label="Real",
        s=10
    )
    plt.scatter(
        X_embedded[labels == "synth", 0],
        X_embedded[labels == "synth", 1],
        color="yellow",
        alpha=0.2,
        label="Synth",
        s=10
    )

    plt.legend()
    plt.title("t-SNE: Real vs. Synth")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    

def generate_tsne_plot(sliced_data: pd.DataFrame, synthetic_data_path: str, save_path: str = "data/08_reporting/tsne_plot.png") -> None:
    """
    Generate a t-SNE plot comparing original and synthetic time series.

    Args:
        sliced_data (pd.DataFrame): Original sliced time series data.
        synthetic_data_path (str): Path to the saved synthetic data (either .npy or .pkl file).
        save_path (str): Path to save the generated t-SNE plot. Defaults to "data/08_reporting/tsne_plot.png".
    """
    sliced_data = sliced_data.drop(columns=['Date', 'Date_Sequence'])

    # Apply the safe_eval function to all columns
    for column in sliced_data.columns:
        # Only apply it to columns that contain strings (skip numeric columns)
        sliced_data[column] = sliced_data[column].apply(lambda x: safe_eval(x) if isinstance(x, str) else x)
    
    # Ensure data is in expected format
    array_of_arrays = np.array(sliced_data.values.flatten().tolist())
    windows = np.expand_dims(array_of_arrays, axis=-1)

    wind_len = windows.shape[1]

    # Remove windows containing NaN values
    valid_windows = []
    for window in array_of_arrays:
        if not np.any(np.isnan(window)):  # Check if any NaN is present in the window
            valid_windows.append(window)

    # Convert the valid windows back to a numpy array and reshape
    valid_windows = np.array(valid_windows)
    windows = np.expand_dims(valid_windows, axis=-1)

    # Load synthetic data (either .npy or .pkl)
    if synthetic_data_path.endswith('.npy'):
        synthetic_data_original_scale = np.load(synthetic_data_path)
    elif synthetic_data_path.endswith('.pkl'):
        with open(synthetic_data_path, 'rb') as f:
            synthetic_data_original_scale = pickle.load(f)

            # Extract and reshape the pickle data
            transformed_data = []

            # Iterate over each item in the dictionary
            for key, value in synthetic_data_original_scale.items():
                # Convert each list of lists into a NumPy array with shape (20, 1)
                value_array = np.array(value)  # Ensure it's a numpy array
                reshaped_value = value_array.reshape(-1, 1)  # Reshape to (20, 1)
                transformed_data.append(reshaped_value)

            stacked_data = np.vstack(transformed_data)
            synthetic_data_original_scale = stacked_data.reshape(-1, wind_len, 1)

            mask = ~np.isnan(synthetic_data_original_scale).any(axis=(1, 2))
            synthetic_data_original_scale = synthetic_data_original_scale[mask]
    else:
        raise ValueError(f"Unsupported file format: {synthetic_data_path}. Please provide a .npy or .pkl file.")

    # Ensure the original and synthetic data have the same shape
    if synthetic_data_original_scale.shape[1:] != windows.shape[1:]:
        raise ValueError(f"Shape mismatch: original {windows.shape}, synthetic {synthetic_data_original_scale.shape}")

    # Generate t-SNE plot
    palette = {"real": "blue", "synth": "yellow"}
   # tsgm.utils.visualize_tsne_unlabeled(
   #     X_gen=synthetic_data_original_scale,
   #     X=windows,
   #     perplexity=10,
   #     markersize=10,
   #     alpha=0.4,
   #     palette=palette
   # )
    plot_tsne_scatter(windows, synthetic_data_original_scale, save_path)

    # Save the plot
#    plt.savefig(save_path)
 #   plt.close()


import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D

def generate_tsne_plot_diffusionTS(
    ori_dict,
    gen_dict,
    save_path= None
):
    """
    Visualize multiple time series (real vs synthetic) in one t-SNE/PCA plot, matching the style of generate_tsne_plot.

    Args:
        ori_dict: dict of original time series per key. Each value is either
            shape (N, T) -- the actual shape produced by this project's
            DiffusionTS pipeline (single-feature, per-ticker windows) -- or
            shape (N, T, D) for a multi-feature series. Both are handled.
        gen_dict: dict of synthetic time series per key, same shape convention.
        analysis: 'tsne' or 'pca'
        compare: max number of samples per series
        save_path: path to save the generated plot
    """
    data = []
    labels = []


    for key in ori_dict:
        ori_data = np.asarray(ori_dict[key])
        gen_data = gen_dict.get(key)

        if ori_data is None or gen_data is None:
            continue
        gen_data = np.asarray(gen_data)
        if ori_data.size == 0 or gen_data.size == 0:
            continue

        compare=100

        sample_size = min(compare, ori_data.shape[0], gen_data.shape[0])
        idx = np.random.permutation(sample_size)

        for j in idx:
            # (T,) if single-feature (N, T); mean over feature axis if (N, T, D)
            ori_sample = ori_data[j] if ori_data.ndim == 2 else np.mean(ori_data[j], axis=1)
            gen_sample = gen_data[j] if gen_data.ndim == 2 else np.mean(gen_data[j], axis=1)

            data.append(ori_sample)
            labels.append('hist')

            data.append(gen_sample)
            labels.append('gen')

    data = np.array(data)

    # Apply dimensionality reduction

    # sklearn renamed TSNE's iteration-count kwarg from n_iter -> max_iter in
    # 1.5 and dropped n_iter entirely in 1.7, so a hardcoded kwarg name isn't
    # portable across installs. Try the current name, then the old name, then
    # fall back to sklearn's own default iteration count.
    try:
        reducer = TSNE(n_components=2, perplexity=10, max_iter=300, verbose=1)
    except TypeError:
        try:
            reducer = TSNE(n_components=2, perplexity=10, n_iter=300, verbose=1)
        except TypeError:
            reducer = TSNE(n_components=2, perplexity=10, verbose=1)

    reduced = reducer.fit_transform(data)

    # Plotting
    plt.figure(figsize=(10, 8))

    palette = {"hist": "blue", "gen": "yellow"}
    markers = {"hist": "<", "gen": "H"}

    for label in ["hist", "gen"]:
        idxs = [i for i, l in enumerate(labels) if l == label]
        plt.scatter(
            reduced[idxs, 0],
            reduced[idxs, 1],
            c=palette[label],
            marker=markers[label],
            alpha=0.3,
            s=30,
            label=label
        )

    # Custom legend
    custom_legend = [
        Line2D([0], [0], marker='<', color='w', label='hist',
               markerfacecolor='blue', markersize=10),
        Line2D([0], [0], marker='o', color='w', label='gen',
               markerfacecolor='yellow', markersize=10)
    ]
    #plt.legend(handles=custom_legend)

    plt.legend(
        bbox_to_anchor=(1, 1),
        loc=1,
        borderaxespad=0,
        fontsize=20,
        markerscale=3,
    )

    # Final plot touches
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()



