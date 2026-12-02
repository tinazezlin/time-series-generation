"""
Native PyTorch conditional GAN (cGAN) -- no Keras/TensorFlow dependency.

WHY THIS FILE EXISTS
--------------------
The existing cGAN.py trains through tsgm's `ConditionalGAN`, which is built
on real `tensorflow.keras` (NOT the Keras-3-torch-backend path TimeGAN went
through -- a different stack entirely). Plain `pip install tensorflow` does
not support AMD ROCm GPUs at all: it silently falls back to CPU with no
error, it does not need `tensorflow-rocm`/a matching ROCm build to even run.
So cGAN was very likely running CPU-only this whole time regardless of the
TimeGAN GPU fix, with no way to tell short of checking `rocm-smi` during a
run. Rewriting natively in torch reuses the exact same, already-validated
GPU path (torch.cuda.is_available() -> True on this box, confirmed via
validate_timegan_torch_gpu.py) instead of requiring a whole separate
TensorFlow-ROCm install and validation cycle.

ARCHITECTURE NOTE (updated - now a faithful port of the real tsgm source)
-----------------------------------------------------------------------------
`architectures.zoo["cgan_base_c4_l1"]` maps to `cGAN_Conv4Architecture` in
tsgm's `tsgm/models/architectures/zoo.py` (fetched from
https://raw.githubusercontent.com/AlexanderVNikitin/tsgm/main/tsgm/models/architectures/zoo.py).
The first version of this file was a from-scratch DCGAN-style reimplementation
that was NOT verified against that source (no internet access at the time)
and turned out to differ substantially once compared:

  Discriminator (real): 4x [Conv1D(stride=2) -> LeakyReLU(0.2) -> Dropout(0.2)]
    with channel widths 64 -> 128 -> 128 -> 128 (kernel=3 throughout), then
    GlobalAvgPool1D -> Dense(1, sigmoid).
    (First version: only 3 conv layers, 64 -> 32 -> 16 channels, stride=2 on
    just 2 of 3 layers -- much shallower/narrower.)

  Generator (real): Dense(8*8*seq_len) -> LeakyReLU(0.2) -> reshape to
    (seq_len, 64) -> 4x [Conv1DTranspose(128, kernel=4, stride=2) ->
    LeakyReLU(0.2)] (16x upsampling) -> Conv1D(1, kernel=8) ->
    LSTM(256, return_sequences=True) -> AveragePooling1D(pool_and_stride)
    back down to length seq_len, where
    pool_and_stride = ceil((upsampled_len + 1) / (seq_len + 1)) -> Conv1D(1,
    kernel=1, activation=tanh).
    (First version: fixed init_len=8 -> F.interpolate directly to seq_len,
    3 plain (non-transposed, non-upsampling) Conv1D layers, and NO LSTM at
    all -- a materially simpler/shallower generator missing the real
    architecture's temporal-sequence modeling component.)

This file now implements that architecture directly in torch (GeneratorNetwork
/ DiscriminatorNetwork below), with Conv1DTranspose padding chosen so stride=2
blocks exactly double the sequence length (Keras 'same'-padding semantics for
kernel=4/stride=2 <=> torch padding=1, output_padding=0), matching the
official architecture layer-for-layer. Same confirmed hyperparameters as
before: latent_dim=16, Adam(lr=2e-4, beta_1=0.5) for both G and D, batch_size=32,
data and RSI both scaled to [-1, 1]. The discriminator's final sigmoid + BCE
in the original is implemented here as a plain Linear output + BCEWithLogitsLoss
(numerically equivalent, just fused for stability -- not a architectural
difference).

CACHING: writes to a SEPARATE experiment folder
(`cgan_experiment_{window_size}_160_torch`) rather than the existing
Keras-run cache directory, so a stale Keras-generated .pkl is never silently
picked up as if it were torch-generated output (they are different models
and not interchangeable).

DROP-IN CONTRACT: `generate_synthetic_cgan_cols_torch` /
`run_cgan_torch` mirror `generate_synthetic_cgan_cols` / `run_cgan`'s
signatures and return shape.
"""
import json
import os
import pickle
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from joblib import Parallel, delayed

from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval
from financial_time_series_generation.nodes.STS import load_tickers
from financial_time_series_generation.nodes.cGAN import calculate_rsi, load_sliced_data

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GeneratorNetwork(nn.Module):
    """
    Faithful port of tsgm's cGAN_Conv4Architecture._build_generator.
    latent (16) + condition (RSI, 1) -> synthetic window (seq_len, 1), range [-1, 1].

    Dense(8*8*seq_len) -> reshape (seq_len, 64) -> 4x ConvTranspose1d(128,
    kernel=4, stride=2) [16x upsampling] -> Conv1d(1, kernel=8) ->
    LSTM(256) -> AveragePool back to seq_len -> Conv1d(1, kernel=1, tanh).
    """

    def __init__(self, latent_dim, cond_dim, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.fc = nn.Linear(latent_dim + cond_dim, 8 * 8 * seq_len)
        self.leaky_fc = nn.LeakyReLU(0.2, inplace=True)

        # 4x Conv1DTranspose(128, kernel=4, stride=2, padding=1, output_padding=0)
        # exactly doubles the sequence length each time (Keras 'same'-padding
        # equivalent for kernel=4/stride=2), matching the original's 4 upsampling
        # blocks going from seq_len -> seq_len*16.
        def up_block(in_ch, out_ch):
            return nn.Sequential(
                nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.up1 = up_block(64, 128)
        self.up2 = up_block(128, 128)
        self.up3 = up_block(128, 128)
        self.up4 = up_block(128, 128)

        # Conv1D(1, kernel=8, padding='same', stride=1). Keras 'same' padding
        # for an even kernel is asymmetric (pads more on the right); torch's
        # Conv1d only supports symmetric padding, so pad manually.
        self.conv_k8 = nn.Conv1d(128, 1, kernel_size=8, padding=0)
        self._k8_pad_left, self._k8_pad_right = 3, 4  # total pad = kernel-1 = 7

        self.lstm = nn.LSTM(input_size=1, hidden_size=256, batch_first=True)

        # pool_and_stride = ceil((upsampled_len + 1) / (seq_len + 1)); for both
        # seq_len=20 and seq_len=60 (the only two window sizes used here),
        # upsampled_len = seq_len*16 and this evaluates to exactly 16, which
        # in turn makes the AvgPool1d(kernel=stride=16) output length exactly
        # seq_len again. Computed dynamically instead of hardcoded so it stays
        # correct if a different window size is ever used.
        upsampled_len = seq_len * 16
        self.pool_and_stride = -(-(upsampled_len + 1) // (seq_len + 1))  # ceil div

        self.out_conv = nn.Conv1d(256, 1, kernel_size=1)
        self.out_act = nn.Tanh()

    def forward(self, z, c):
        x = torch.cat([z, c], dim=1)                     # (B, latent+cond)
        x = self.leaky_fc(self.fc(x))                     # (B, 8*8*seq_len)
        x = x.view(x.size(0), 64, self.seq_len)            # (B, 64, seq_len)

        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)                                    # (B, 128, seq_len*16)

        x = F.pad(x, (self._k8_pad_left, self._k8_pad_right))
        x = self.conv_k8(x)                                # (B, 1, seq_len*16)

        x = x.transpose(1, 2)                              # (B, seq_len*16, 1)
        x, _ = self.lstm(x)                                # (B, seq_len*16, 256)
        x = x.transpose(1, 2)                              # (B, 256, seq_len*16)

        x = F.avg_pool1d(x, kernel_size=self.pool_and_stride, stride=self.pool_and_stride)  # (B, 256, seq_len)

        x = self.out_act(self.out_conv(x))                 # (B, 1, seq_len)
        return x.transpose(1, 2)                            # (B, seq_len, 1)


class DiscriminatorNetwork(nn.Module):
    """
    Faithful port of tsgm's cGAN_Conv4Architecture._build_discriminator.
    window (seq_len, 1) + condition (RSI, 1, broadcast) -> real/fake logit.

    4x [Conv1d(stride=2, kernel=3) -> LeakyReLU(0.2) -> Dropout(0.2)],
    channels 64 -> 128 -> 128 -> 128, then GlobalAvgPool -> Linear(1).
    (Original ends in Dense(1, sigmoid); here we keep a plain Linear output
    and pair it with BCEWithLogitsLoss in the training loop below, which is
    numerically equivalent but more stable -- not an architectural change.)
    """

    def __init__(self, cond_dim, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.cond_dim = cond_dim

        def down_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.2),
            )

        self.down1 = down_block(1 + cond_dim, 64)
        self.down2 = down_block(64, 128)
        self.down3 = down_block(128, 128)
        self.down4 = down_block(128, 128)

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 1)

    def forward(self, x, c):
        x = x.transpose(1, 2)                                    # (B, 1, seq_len)
        c_expand = c.unsqueeze(-1).expand(-1, -1, self.seq_len)  # (B, cond_dim, seq_len)
        x = torch.cat([x, c_expand], dim=1)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.down4(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x).squeeze(-1)  # (B,) logits


class _CondDataset(Dataset):
    def __init__(self, X, C):
        self.X = X  # (N, seq_len, 1)
        self.C = C  # (N, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.C[idx]


def _train_cgan_torch(X_train, scaled_rsi, seq_len, epochs, device,
                       latent_dim=16, batch_size=32, lr=2e-4, beta1=0.5):
    n_samples = X_train.shape[0]
    eff_batch_size = min(batch_size, n_samples)

    X_t = torch.tensor(X_train, dtype=torch.float32, device=device)         # (N, seq_len, 1)
    C_t = torch.tensor(scaled_rsi, dtype=torch.float32, device=device)      # (N, 1)

    loader = DataLoader(_CondDataset(X_t, C_t), batch_size=eff_batch_size, shuffle=True, drop_last=False)

    G = GeneratorNetwork(latent_dim, cond_dim=1, seq_len=seq_len).to(device)
    D = DiscriminatorNetwork(cond_dim=1, seq_len=seq_len).to(device)

    g_opt = torch.optim.Adam(G.parameters(), lr=lr, betas=(beta1, 0.999))
    d_opt = torch.optim.Adam(D.parameters(), lr=lr, betas=(beta1, 0.999))
    bce = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        for X_mb, C_mb in loader:
            bs = X_mb.shape[0]
            ones = torch.ones(bs, device=device)
            zeros = torch.zeros(bs, device=device)

            # --- Discriminator step ---
            z = torch.randn(bs, latent_dim, device=device)
            with torch.no_grad():
                fake = G(z, C_mb)
            d_real_logits = D(X_mb, C_mb)
            d_fake_logits = D(fake, C_mb)
            d_loss = bce(d_real_logits, ones) + bce(d_fake_logits, zeros)
            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()

            # --- Generator step (non-saturating) ---
            z = torch.randn(bs, latent_dim, device=device)
            fake = G(z, C_mb)
            g_logits = D(fake, C_mb)
            g_loss = bce(g_logits, ones)
            g_opt.zero_grad()
            g_loss.backward()
            g_opt.step()

    return G


def _generate_cgan_torch(G, scaled_rsi, device):
    G.eval()
    n_samples = scaled_rsi.shape[0]
    with torch.no_grad():
        z = torch.randn(n_samples, G.fc.in_features - scaled_rsi.shape[1], device=device)
        C_t = torch.tensor(scaled_rsi, dtype=torch.float32, device=device)
        X_gen = G(z, C_t)
    return X_gen.cpu().numpy()


def _train_single_cgan_torch(ticker, col_data, seq_len, save_dir, epochs, device_str):
    """Same contract as cGAN._train_single_cgan, native-torch backend."""
    import torch as _torch

    output_path = f"{save_dir}/{ticker}_synthetic.pkl"
    if os.path.exists(output_path):
        with open(output_path, "rb") as f:
            return {"ticker": ticker, "data": pickle.load(f), "status": "cached", "elapsed": 0}

    start_time = time.time()
    try:
        data = col_data.apply(safe_eval)
        array_of_arrays = np.array(data.dropna().tolist(), dtype=object)

        valid_windows = []
        rsi_values = []
        for window in array_of_arrays:
            numeric_window = np.array(window, dtype=np.float32)
            if not np.isnan(numeric_window).any():
                valid_windows.append(numeric_window)
                rsi_values.append(calculate_rsi(numeric_window, seq_len))

        if len(valid_windows) < 4:  # too few for a meaningful batch
            return {"ticker": ticker, "data": None, "status": "skipped", "elapsed": time.time() - start_time}

        valid_windows = np.array(valid_windows)
        rsi_values = np.array(rsi_values).reshape(-1, 1)
        windows = np.expand_dims(valid_windows, axis=-1)  # (N, seq_len, 1)

        scaler = MinMaxScaler(feature_range=(-1, 1))
        X_train = scaler.fit_transform(windows.reshape(-1, 1)).reshape(windows.shape).astype(np.float32)

        rsi_scaler = MinMaxScaler(feature_range=(-1, 1))
        scaled_rsi = rsi_scaler.fit_transform(rsi_values).astype(np.float32)

        device = _torch.device(device_str)
        G = _train_cgan_torch(X_train, scaled_rsi, seq_len, epochs, device)
        X_gen = _generate_cgan_torch(G, scaled_rsi, device)

        synthetic_data_original_scale = scaler.inverse_transform(
            X_gen.reshape(-1, 1)
        ).reshape(X_gen.shape)

        with open(output_path, "wb") as f:
            pickle.dump(synthetic_data_original_scale, f)

        return {
            "ticker": ticker,
            "data": synthetic_data_original_scale,
            "status": "completed",
            "elapsed": time.time() - start_time,
        }
    except Exception as e:
        return {"ticker": ticker, "data": None, "status": "error", "error": str(e),
                 "elapsed": time.time() - start_time}


def generate_synthetic_cgan_cols_torch(
    sliced_data: pd.DataFrame, window_size: int, epochs: int = 700, num_jobs: int = None
) -> dict:
    """Drop-in, Keras/TF-free replacement for cGAN.generate_synthetic_cgan_cols."""
    experiment_name = f"cgan_experiment_{window_size}_160_torch"
    save_dir = f"{project_path}/data/05_synthetic_data/{experiment_name}"
    os.makedirs(save_dir, exist_ok=True)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    if num_jobs is None:
        num_jobs = 1 if device_str == "cuda" else max(1, mp.cpu_count() - 1)

    n_tickers = len(sliced_data.columns)
    print(f"[cGAN-torch] device={device_str}, {n_tickers} tickers x {epochs} epochs, num_jobs={num_jobs}")

    results_list = Parallel(n_jobs=num_jobs, verbose=10, backend="threading")(
        delayed(_train_single_cgan_torch)(ticker, sliced_data[ticker], window_size, save_dir, epochs, device_str)
        for ticker in sliced_data.columns
    )

    synthetic_results = {}
    ticker_runtime_log = {}
    completed = skipped = 0
    total_time = 0.0
    for result in results_list:
        ticker = result["ticker"]
        ticker_runtime_log[ticker] = result["elapsed"]
        if result["status"] in ("completed", "cached"):
            synthetic_results[ticker] = result["data"]
            completed += 1
            total_time += result["elapsed"]
            print(f"[cGAN-torch] done {ticker}: {result['elapsed']:.2f}s")
        elif result["status"] == "skipped":
            skipped += 1
            print(f"[cGAN-torch] skip {ticker}: no valid windows")
        elif result["status"] == "error":
            print(f"[cGAN-torch] error {ticker}: {result.get('error')}")

    final_output_path = f"{project_path}/data/05_synthetic_data/cgan_synthetic_paral_{window_size}_160_torch.pkl"
    if synthetic_results:
        with open(final_output_path, "wb") as f:
            pickle.dump(synthetic_results, f)
        print(f"[cGAN-torch] Saved {len(synthetic_results)} tickers -> {final_output_path}")

    runtime_path = f"{project_path}/data/05_synthetic_data/runtime/cgan_torch_ticker_runtime_log_{window_size}.json"
    os.makedirs(os.path.dirname(runtime_path), exist_ok=True)
    with open(runtime_path, "w") as f:
        json.dump(ticker_runtime_log, f, indent=4)

    print(f"\n[cGAN-torch] Completed: {completed}/{n_tickers}, Skipped: {skipped}/{n_tickers}, "
          f"Total: {total_time:.2f}s" + (f", avg/ticker: {total_time/completed:.2f}s" if completed else ""))
    return synthetic_results


def run_cgan_torch(window_size, epochs: int = 700, num_jobs: int = None):
    """Drop-in, Keras/TF-free replacement for cGAN.run_cgan. Same 160-ticker
    filtering convention (hardcoded to tickers_160.txt, matching the
    original)."""
    print("Running cGAN (torch)")
    start_time = time.time()

    sliced_data = load_sliced_data(window_size)

    tickers_file = "data/05_synthetic_data/tickers_160.txt"
    saved_tickers = load_tickers(tickers_file)
    filtered_columns = [col for col in sliced_data.columns if col in saved_tickers]
    sliced_data = sliced_data[filtered_columns]
    print(f"[cGAN-torch] Filtered to {len(filtered_columns)} tickers via {tickers_file}")

    result = generate_synthetic_cgan_cols_torch(sliced_data, window_size, epochs=epochs, num_jobs=num_jobs)

    elapsed_time = time.time() - start_time
    log_file_path = f"{project_path}/data/05_synthetic_data/runtime/cgan_torch_runtime_log_160.json"
    runtime_data = {}
    if os.path.exists(log_file_path):
        with open(log_file_path, "r") as f:
            runtime_data = json.load(f)
    runtime_data[f"window_size_{window_size}"] = elapsed_time
    with open(log_file_path, "w") as f:
        json.dump(runtime_data, f, indent=4)

    print(f"[cGAN-torch] execution for window size {window_size} took {elapsed_time:.2f} seconds.")
    return result
