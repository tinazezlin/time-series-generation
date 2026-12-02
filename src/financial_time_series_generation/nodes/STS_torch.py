"""
Native PyTorch, GPU-BATCHED Structural Time Series (STS) -- no TensorFlow/
TFP dependency.

WHY THIS IS A BETTER GPU CANDIDATE THAN TIMEGAN/CGAN WERE
----------------------------------------------------------
STS.py's train_sts fits ONE tiny state-space model (order-1 autoregressive +
5-season seasonal component, 4 free parameters) PER WINDOW, completely
independently of every other window. On CPU, this repo parallelizes across
*processes* (one window per joblib worker) -- which is why it pegs every
core yet still took ~21 hours for 160 tickers (Table tab:runtime_comparison)
and is slow again now at 247 tickers x 2 window sizes.

But because each window's fit is statistically independent, ALL of a
ticker's windows can be stacked into a single batch dimension and fit
SIMULTANEOUSLY with one vectorized Kalman filter pass per gradient step --
thousands of tiny models trained in parallel as one GPU computation, instead
of one CPU process per model. This is a much better structural fit for GPU
than TimeGAN/cGAN (which are each one moderate-sized model per ticker), so
the expected win here is bigger, not just parity.

MODEL (matches STS.py's train_sts): Sum(Autoregressive(order=1),
Seasonal(num_seasons=5)) -- a linear-Gaussian state-space model:
    state z_t = [ar_t, s_t (5-dim cyclic seasonal state)]
    ar_t  = phi * ar_{t-1} + N(0, level_scale^2)
    s_t   = cyclic_shift(s_{t-1}) with N(0, drift_scale^2) injected into the
            slot that just rotated to the front
    y_t   = ar_t + s_t[0] + N(0, obs_noise_scale^2)
Four free parameters per window (phi, level_scale, drift_scale,
obs_noise_scale), fit via the SAME statistical technique TFP's
build_factored_surrogate_posterior + fit_surrogate_posterior use: a
mean-field Gaussian variational posterior over transformed (unconstrained)
parameters, reparameterized sampling, an exact Gaussian log-likelihood from
a Kalman filter, and Adam-maximized ELBO.

HONEST CAVEATS
--------------
- The exact TFP internals (prior scales, initialization, exact seasonal
  state-space parameterization) weren't available to inspect here (no
  internet access to pip install tensorflow_probability / read its source).
  This is a from-scratch, standard reimplementation of the same class of
  model, not a verified bit-for-bit port. If exact parity matters for the
  final paper numbers, this needs validation.
- VALIDATE BEFORE TRUSTING: run validate_sts_torch.py, which compares basic
  summary statistics (mean, std, lag-1 autocorrelation) of this module's
  output against the real TFP-generated .pkl files already sitting in
  data/05_synthetic_data/sts_experiment_{window_size}/ from the run you have
  in progress -- so you have a concrete, data-backed sanity check rather
  than trusting a from-scratch statistical model blind.
- PRE-EXISTING BEHAVIOR PRESERVED: the current run_sts/generate_synthetic_sts_cols
  never passes num_variational_steps/steps_forw/num_samples through from
  window_size, so STS.py's train_sts always uses its function defaults
  (num_variational_steps=150, steps_forw=20, num_samples=1) REGARDLESS of
  window_size -- meaning window_size=60 currently generates length-20
  synthetic sequences too, not length-60. That looks like a pre-existing
  bug/oversight, not something introduced here. This module replicates that
  exact behavior for drop-in parity; flag if you want it fixed instead
  (trivial one-line change once decided).

DROP-IN CONTRACT: run_sts_torch(window_size, filter_tickers) mirrors
STS.run_sts's signature/return; generate_synthetic_sts_cols_torch mirrors
generate_synthetic_sts_cols. No num_jobs needed -- batching across windows on
GPU replaces joblib's per-window CPU parallelism entirely.
"""
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

from financial_time_series_generation.nodes.TimeGAN_tsgm import safe_eval
from financial_time_series_generation.nodes.STS import load_tickers, load_sliced_data, log_runtime

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

NUM_SEASONS = 5
STATE_DIM = 1 + NUM_SEASONS  # 1 AR + 5 seasonal


def _build_F_Q(phi, level_scale, drift_scale, device):
    """phi, level_scale, drift_scale: (B,) tensors. Returns F, Q: (B, D, D)."""
    B = phi.shape[0]
    D = STATE_DIM
    F = torch.zeros(B, D, D, device=device)
    Q = torch.zeros(B, D, D, device=device)

    F[:, 0, 0] = phi
    Q[:, 0, 0] = level_scale ** 2

    # Seasonal block (indices 1..5): cyclic right-shift, new_s[i] = old_s[(i-1) mod 5].
    # Noise injected only into the slot that just rotated to the front (index 1
    # in the combined state = index 0 of the seasonal sub-vector).
    for i in range(NUM_SEASONS):
        j = (i - 1) % NUM_SEASONS
        F[:, 1 + i, 1 + j] = 1.0
    Q[:, 1, 1] = drift_scale ** 2

    return F, Q


# Observation vector: AR state (index 0) + current season effect (index 1).
_H = None
def _get_H(device):
    global _H
    if _H is None or _H.device != device:
        _H = torch.zeros(STATE_DIM, device=device)
        _H[0] = 1.0
        _H[1] = 1.0
    return _H


def _kalman_filter_forward(y, F, Q, R, z0_cov_scale=10.0, return_final_state=False):
    """
    y: (B, T). F, Q: (B, D, D) (constant over t). R: (B,) obs noise variance.
    Returns per-window Gaussian log-likelihood (B,), and optionally the final
    filtered state mean/covariance (z_T, P_T) -- the posterior over the
    state AT THE END of the observed window. That final state is what
    generation/forecasting needs to continue from (it's what actually
    "knows" the real series' level); a fresh z=0 prior does not.
    """
    B, T = y.shape
    D = F.shape[-1]
    device = y.device
    H = _get_H(device)

    z = torch.zeros(B, D, device=device)
    P = torch.eye(D, device=device).unsqueeze(0).expand(B, D, D).contiguous() * z0_cov_scale
    I_mat = torch.eye(D, device=device).unsqueeze(0).expand(B, D, D)
    loglik = torch.zeros(B, device=device)
    two_pi = torch.tensor(2 * torch.pi, device=device)

    for t in range(T):
        z_pred = torch.bmm(F, z.unsqueeze(-1)).squeeze(-1)                    # (B, D)
        P_pred = torch.bmm(torch.bmm(F, P), F.transpose(1, 2)) + Q            # (B, D, D)
        P_pred = 0.5 * (P_pred + P_pred.transpose(1, 2))                      # guard against roundoff asymmetry

        Hz = (z_pred * H).sum(-1)                                              # (B,)
        resid = y[:, t] - Hz
        HP = torch.einsum('d,bde->be', H, P_pred)                              # (B, D)
        S = torch.einsum('be,e->b', HP, H) + R
        S = S.clamp_min(1e-6)

        K = HP / S.unsqueeze(-1)                                               # (B, D)
        z = z_pred + K * resid.unsqueeze(-1)

        # Joseph stabilized covariance update: P = (I-KH) P_pred (I-KH)^T + K R K^T.
        # Mathematically equal to the simpler P_pred - K@HP, but stays
        # numerically PSD/symmetric in float32 over many recursive steps and
        # thousands of batched windows -- the plain form occasionally produced
        # a P with a slightly-negative eigenvalue (roundoff cancellation),
        # which crashed the later Cholesky call on whichever window hit it.
        KH = torch.einsum('bd,e->bde', K, H)                                   # (B, D, D)
        IKH = I_mat - KH
        P = torch.bmm(torch.bmm(IKH, P_pred), IKH.transpose(1, 2)) \
            + torch.einsum('bd,be,b->bde', K, K, R)
        P = 0.5 * (P + P.transpose(1, 2))

        loglik = loglik - 0.5 * (torch.log(two_pi * S) + resid ** 2 / S)

    if return_final_state:
        return loglik, z, P
    return loglik


def _safe_cholesky(M, jitter=1e-6, max_tries=6):
    """Cholesky with symmetrization + escalating jitter fallback. Kalman filter
    covariances are PSD in theory, but float32 roundoff across thousands of
    batched windows and many recursive steps can occasionally produce a matrix
    that's PSD in exact arithmetic but not quite in floating point -- rather
    than let one bad window crash the whole batched column, nudge the
    diagonal until it factorizes."""
    D = M.shape[-1]
    eye = torch.eye(D, device=M.device, dtype=M.dtype)
    M = 0.5 * (M + M.transpose(-1, -2))
    for attempt in range(max_tries):
        try:
            return torch.linalg.cholesky(M + eye * jitter)
        except RuntimeError:
            jitter *= 10
    # Last resort: clip negative eigenvalues directly rather than raise.
    eigvals, eigvecs = torch.linalg.eigh(M)
    eigvals = eigvals.clamp_min(jitter)
    M_fixed = eigvecs @ torch.diag_embed(eigvals) @ eigvecs.transpose(-1, -2)
    return torch.linalg.cholesky(M_fixed + eye * jitter)


def _kalman_log_likelihood(y, F, Q, R, z0_cov_scale=10.0):
    return _kalman_filter_forward(y, F, Q, R, z0_cov_scale=z0_cov_scale, return_final_state=False)


def _transform(raw_phi, raw_level, raw_drift, raw_obs, y_std):
    phi = torch.tanh(raw_phi)                              # stationarity: |phi| < 1
    level_scale = torch.nn.functional.softplus(raw_level) * y_std + 1e-4
    drift_scale = torch.nn.functional.softplus(raw_drift) * y_std + 1e-4
    obs_noise_scale = torch.nn.functional.softplus(raw_obs) * y_std + 1e-4
    return phi, level_scale, drift_scale, obs_noise_scale


def fit_and_generate_sts_batch(
    windows: np.ndarray, num_variational_steps: int = 150, steps_forw: int = 20,
    num_samples: int = 1, device: str = "cpu", lr: float = 0.05,
):
    """
    windows: (B, seq_len) array -- all windows for one ticker, fit simultaneously.
    Returns: list of length B, each entry an (steps_forw,) array if num_samples==1,
    else (num_samples, steps_forw) -- matching the shape convention the rest of
    the pipeline already expects from tsgm's .generate(num_samples).
    """
    device = torch.device(device)
    B = windows.shape[0]
    y = torch.tensor(windows, dtype=torch.float32, device=device)   # (B, T)
    y_std = y.std(dim=1).clamp_min(1e-3)                             # (B,) per-window scale for weakly-informative priors

    # Variational parameters: mean + log-std, per window, per raw parameter.
    var_mean = torch.zeros(B, 4, device=device, requires_grad=True)
    var_logstd = torch.full((B, 4), -1.0, device=device, requires_grad=True)

    opt = torch.optim.Adam([var_mean, var_logstd], lr=lr)
    prior_std = 1.0  # weak N(0,1) prior on the unconstrained parameters

    for _ in range(num_variational_steps):
        opt.zero_grad()
        eps = torch.randn_like(var_mean)
        var_std = torch.nn.functional.softplus(var_logstd) + 1e-4
        raw = var_mean + var_std * eps                                  # (B, 4) reparameterized sample

        phi, level_scale, drift_scale, obs_noise_scale = _transform(
            raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3], y_std
        )
        F, Q = _build_F_Q(phi, level_scale, drift_scale, device)
        loglik = _kalman_log_likelihood(y, F, Q, obs_noise_scale ** 2)   # (B,)

        logprior = (-0.5 * (raw ** 2) / (prior_std ** 2)).sum(dim=1)     # (B,) up to additive const
        logq = (-0.5 * eps ** 2 - torch.log(var_std)).sum(dim=1)         # (B,) up to additive const

        elbo = loglik + logprior - logq                                  # (B,)
        loss = -elbo.mean()
        loss.backward()
        opt.step()

    # --- Generation: continue from the FILTERED END STATE, not a fresh z=0 prior ---
    # A fresh-zero start would forget the real series' level entirely (the AR
    # component is a zero-mean process by construction) and generated
    # sequences would drift straight back to ~0 regardless of how well the
    # model fits -- this is what forecasting/generation is actually supposed
    # to continue from: the posterior over the state AT THE END of the
    # observed window, which is where the real price level lives.
    results = []
    with torch.no_grad():
        var_std = torch.nn.functional.softplus(var_logstd) + 1e-4

        # Point-estimate parameters (variational mean) used only to compute the
        # filtered end-state to seed generation from -- a plug-in approximation,
        # not full posterior propagation, but sufficient to fix the level bug.
        phi0, level0, drift0, obs0 = _transform(
            var_mean[:, 0], var_mean[:, 1], var_mean[:, 2], var_mean[:, 3], y_std
        )
        F0, Q0 = _build_F_Q(phi0, level0, drift0, device)
        _, z_final, P_final = _kalman_filter_forward(y, F0, Q0, obs0 ** 2, return_final_state=True)
        L_final = _safe_cholesky(P_final)

        all_samples = torch.zeros(num_samples, B, steps_forw, device=device)

        for s in range(num_samples):
            eps = torch.randn_like(var_mean)
            raw = var_mean + var_std * eps
            phi, level_scale, drift_scale, obs_noise_scale = _transform(
                raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3], y_std
            )
            F, Q = _build_F_Q(phi, level_scale, drift_scale, device)
            H = _get_H(device)

            # Seed z from N(z_final, P_final) -- the fitted end-of-window state --
            # instead of zeros.
            z = z_final + torch.bmm(L_final, torch.randn(B, STATE_DIM, 1, device=device)).squeeze(-1)
            L_Q = _safe_cholesky(Q)
            for t in range(steps_forw):
                process_noise = torch.bmm(L_Q, torch.randn(B, STATE_DIM, 1, device=device)).squeeze(-1)
                z = torch.bmm(F, z.unsqueeze(-1)).squeeze(-1) + process_noise
                obs_noise = torch.randn(B, device=device) * obs_noise_scale
                all_samples[s, :, t] = (z * H).sum(-1) + obs_noise

        all_samples = all_samples.cpu().numpy()  # (num_samples, B, steps_forw)

    for b in range(B):
        results.append(all_samples[0, b] if num_samples == 1 else all_samples[:, b, :])

    return results


def generate_synthetic_sts_from_sliced_torch(
    sliced_df: pd.DataFrame, column: str, save_dir: str,
    num_variational_steps: int = 150, steps_forw: int = 20, num_samples: int = 1,
    log_file_path=None, device: str = None,
):
    """Same contract/caching behavior as STS.generate_synthetic_sts_from_sliced,
    but fits ALL of this column's windows in one batched GPU pass instead of
    one CPU process per window."""
    os.makedirs(save_dir, exist_ok=True)
    output_path = f"{save_dir}/{column}_synthetic.pkl"
    if os.path.exists(output_path):
        print(f"Skipping {column}, already processed.")
        with open(output_path, "rb") as f:
            return column, pickle.load(f)

    print(f"Training STS-torch for column: {column}")
    assert column in sliced_df.columns, f"Column '{column}' not found in DataFrame"

    start_time = time.time()
    windows = np.array(
        [np.array(safe_eval(row[column]), dtype=np.float32) for _, row in sliced_df.iterrows()]
    )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    synthetic_forecasts = fit_and_generate_sts_batch(
        windows, num_variational_steps=num_variational_steps, steps_forw=steps_forw,
        num_samples=num_samples, device=device,
    )

    elapsed_time = time.time() - start_time
    with open(output_path, "wb") as f:
        pickle.dump(np.array(synthetic_forecasts), f)

    if log_file_path:
        log_runtime(log_file_path, column, elapsed_time)

    return column, np.array(synthetic_forecasts)


def generate_synthetic_sts_cols_torch(sliced_data: pd.DataFrame, window_size: int) -> dict:
    """Drop-in, TF/TFP-free replacement for STS.generate_synthetic_sts_cols.
    Processes tickers one at a time (same per-ticker .pkl caching as before),
    but each ticker's windows are fit as ONE batched GPU call, not
    joblib-parallelized CPU processes."""
    experiment_name = f"sts_experiment_{window_size}_torch"
    save_dir = f"{project_path}/data/05_synthetic_data/{experiment_name}"
    os.makedirs(save_dir, exist_ok=True)

    log_file_path = f"{project_path}/data/05_synthetic_data/sts_torch_runtime_log.json"

    synthetic_results = {}
    for col in sliced_data.columns:
        try:
            col, synthetic_data = generate_synthetic_sts_from_sliced_torch(
                sliced_data, col, save_dir, log_file_path=log_file_path
            )
            if synthetic_data is not None:
                synthetic_results[col] = synthetic_data
        except Exception as e:
            print(f"Error processing column {col}: {e}")
            continue

    final_output_path = f"{project_path}/data/05_synthetic_data/sts_synthetic_paral_{window_size}_torch.pkl"
    with open(final_output_path, "wb") as f:
        pickle.dump(synthetic_results, f)

    return synthetic_results


def run_sts_torch(window_size, filter_tickers: int = None):
    """Drop-in, TF/TFP-free replacement for STS.run_sts. Same
    filter_tickers==250/else convention as the original."""
    print(f"Running STS-torch for window size {window_size}")
    log_file_path = f"{project_path}/data/05_synthetic_data/sts_torch_runtime_log.json"

    sliced_data = load_sliced_data(window_size)

    if filter_tickers:
        tickers_file = (
            "data/05_synthetic_data/tickers.txt" if filter_tickers == 250
            else "data/05_synthetic_data/tickers_160.txt"
        )
        saved_tickers = load_tickers(tickers_file)
        filtered_columns = [col for col in sliced_data.columns if col in saved_tickers]
        sliced_data = sliced_data[filtered_columns]
        print(f"[STS-torch] Filtered to {len(filtered_columns)} tickers via {tickers_file}")

    total_start_time = time.time()
    result = generate_synthetic_sts_cols_torch(sliced_data, window_size)
    total_elapsed_time = time.time() - total_start_time

    log_runtime(log_file_path, f"total_window_{window_size}", total_elapsed_time)
    print(f"Total STS-torch execution for window size {window_size} took {total_elapsed_time:.2f} seconds.")
    return result
