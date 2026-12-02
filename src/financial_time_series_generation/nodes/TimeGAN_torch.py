"""
Native PyTorch TimeGAN -- no Keras, no tsgm dependency for this model.

WHY THIS FILE EXISTS
--------------------
tsgm's TimeGAN routes training through Keras 3's torch backend. Keras creates
its Adam optimizer's momentum/velocity "slot" state lazily, the first time
each variable is touched, through its own device-placement layer. In Keras
3.15.0 that layer does not reliably keep the slot state on the same device as
the model's own parameters -- causing a recurring
"Expected all tensors ... cuda:0 and cpu" RuntimeError that persisted even
after fixing tsgm's own data-tensor device bug (_get_data_batch) and
reverting a global torch.set_default_device("cuda") workaround. Source dumps
of TimeGAN.compile / _move_models_to_device / _define_timegan confirmed there
is no hook in tsgm's public API to control this -- it's a Keras-internal
issue.

Plain torch.optim.Adam does not have this problem: it creates its state
lazily too, but it does so by reading the device off the parameter tensor
directly at the moment of first use, with no intermediate abstraction layer.
As long as `model.to(device)` happens before the optimizers are constructed
(same order used below), every optimizer state tensor is born on the correct
device. This is the whole reason to drop Keras for this one model.

ARCHITECTURE / FIDELITY
------------------------
Same paper, same architecture as tsgm's TimeGAN and the original Yoon et al.
(NeurIPS 2019) reference: embedder/recovery/supervisor/generator/discriminator
GRU networks, trained in three phases (embedding -> supervised -> joint
adversarial). Code structure adapted from the well-known pure-PyTorch port
https://github.com/birdx0810/timegan-pytorch (MIT-licensed), trimmed of its
CLI/TensorBoard/checkpoint-to-disk scaffolding and adapted to this project's
per-ticker windowed-training contract (see TimeGAN_tsgm.py).

Hyperparameters kept identical to the existing paper/pipeline configuration:
hidden_dim=24, 3 GRU layers, batch_size=128, gamma=1.0. Z_dim (noise
dimensionality) is set equal to n_features (=1 here), matching the original
TimeGAN reference implementation's convention (z_dim = data_dim).

ONE NEW HYPERPARAMETER vs. the tsgm version: `dis_thresh` (discriminator
training-skip threshold, default 0.15). This is a standard TimeGAN training
trick (skip the discriminator update when it's already "winning" too
easily) present in both the original and this pytorch port, but NOT
previously exposed by tsgm's wrapper (it presumably hardcodes something
equivalent internally, or omits it). If this module is adopted for the final
paper numbers, disclose dis_thresh=0.15 in the implementation section
alongside the other TimeGAN hyperparameters, since it's a genuine, if minor,
methodological difference from the previously-reported runs.

EPOCH BUDGETING: tsgm exposes a single `epochs` knob; this native version has
three phases. To keep the total training compute comparable to a run at
`epochs` under the old code (rather than silently tripling cost), the epoch
budget is split evenly across the three phases: epochs=1000 -> ~333 per
phase. This is a judgment call, not a literature-mandated split -- flag it in
the write-up if adopted.

DROP-IN CONTRACT: generate_synthetic_timegan_paral_torch has the exact same
signature and return shape as
TimeGAN_tsgm.generate_synthetic_timegan_paral: dict {ticker: [[window_size
floats], ...]} in original (unscaled) units.
"""
import time
import types

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from joblib import Parallel, delayed
import multiprocessing as mp


# ---------------------------------------------------------------------------
# Network definitions
# ---------------------------------------------------------------------------

def _init_gru_xavier(rnn):
    with torch.no_grad():
        for name, param in rnn.named_parameters():
            if 'weight_ih' in name or 'weight_hh' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'bias_ih' in name:
                param.data.fill_(1)
            elif 'bias_hh' in name:
                param.data.fill_(0)


def _init_linear_xavier(linear):
    with torch.no_grad():
        for name, param in linear.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                param.data.fill_(0)


class EmbeddingNetwork(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.emb_rnn = nn.GRU(args.feature_dim, args.hidden_dim, args.num_layers, batch_first=True)
        self.emb_linear = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.emb_sigmoid = nn.Sigmoid()
        _init_gru_xavier(self.emb_rnn)
        _init_linear_xavier(self.emb_linear)

    def forward(self, X, T):
        packed = nn.utils.rnn.pack_padded_sequence(X, T, batch_first=True, enforce_sorted=False)
        H_o, _ = self.emb_rnn(packed)
        H_o, _ = nn.utils.rnn.pad_packed_sequence(H_o, batch_first=True, total_length=X.shape[1])
        return self.emb_sigmoid(self.emb_linear(H_o))


class RecoveryNetwork(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.rec_rnn = nn.GRU(args.hidden_dim, args.hidden_dim, args.num_layers, batch_first=True)
        self.rec_linear = nn.Linear(args.hidden_dim, args.feature_dim)
        _init_gru_xavier(self.rec_rnn)
        _init_linear_xavier(self.rec_linear)

    def forward(self, H, T):
        packed = nn.utils.rnn.pack_padded_sequence(H, T, batch_first=True, enforce_sorted=False)
        H_o, _ = self.rec_rnn(packed)
        H_o, _ = nn.utils.rnn.pad_packed_sequence(H_o, batch_first=True, total_length=H.shape[1])
        return self.rec_linear(H_o)


class SupervisorNetwork(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.sup_rnn = nn.GRU(args.hidden_dim, args.hidden_dim, max(1, args.num_layers - 1), batch_first=True)
        self.sup_linear = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.sup_sigmoid = nn.Sigmoid()
        _init_gru_xavier(self.sup_rnn)
        _init_linear_xavier(self.sup_linear)

    def forward(self, H, T):
        packed = nn.utils.rnn.pack_padded_sequence(H, T, batch_first=True, enforce_sorted=False)
        H_o, _ = self.sup_rnn(packed)
        H_o, _ = nn.utils.rnn.pad_packed_sequence(H_o, batch_first=True, total_length=H.shape[1])
        return self.sup_sigmoid(self.sup_linear(H_o))


class GeneratorNetwork(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.gen_rnn = nn.GRU(args.Z_dim, args.hidden_dim, args.num_layers, batch_first=True)
        self.gen_linear = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.gen_sigmoid = nn.Sigmoid()
        _init_gru_xavier(self.gen_rnn)
        _init_linear_xavier(self.gen_linear)

    def forward(self, Z, T):
        packed = nn.utils.rnn.pack_padded_sequence(Z, T, batch_first=True, enforce_sorted=False)
        H_o, _ = self.gen_rnn(packed)
        H_o, _ = nn.utils.rnn.pad_packed_sequence(H_o, batch_first=True, total_length=Z.shape[1])
        return self.gen_sigmoid(self.gen_linear(H_o))


class DiscriminatorNetwork(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.dis_rnn = nn.GRU(args.hidden_dim, args.hidden_dim, args.num_layers, batch_first=True)
        self.dis_linear = nn.Linear(args.hidden_dim, 1)
        _init_gru_xavier(self.dis_rnn)
        _init_linear_xavier(self.dis_linear)

    def forward(self, H, T):
        packed = nn.utils.rnn.pack_padded_sequence(H, T, batch_first=True, enforce_sorted=False)
        H_o, _ = self.dis_rnn(packed)
        H_o, _ = nn.utils.rnn.pad_packed_sequence(H_o, batch_first=True, total_length=H.shape[1])
        return self.dis_linear(H_o).squeeze(-1)


class TimeGANTorch(nn.Module):
    """Native-PyTorch TimeGAN. gamma=1.0 fixed, matching the existing tsgm config."""

    def __init__(self, args):
        super().__init__()
        self.device = args.device
        self.embedder = EmbeddingNetwork(args)
        self.recovery = RecoveryNetwork(args)
        self.generator = GeneratorNetwork(args)
        self.supervisor = SupervisorNetwork(args)
        self.discriminator = DiscriminatorNetwork(args)

    def _recovery_forward(self, X, T):
        H = self.embedder(X, T)
        X_tilde = self.recovery(H, T)
        H_hat_sup = self.supervisor(H, T)
        G_loss_S = F.mse_loss(H_hat_sup[:, :-1, :], H[:, 1:, :])
        E_loss_T0 = F.mse_loss(X_tilde, X)
        E_loss0 = 10 * torch.sqrt(E_loss_T0)
        E_loss = E_loss0 + 0.1 * G_loss_S
        return E_loss, E_loss0, E_loss_T0

    def _supervisor_forward(self, X, T):
        H = self.embedder(X, T)
        H_hat_sup = self.supervisor(H, T)
        return F.mse_loss(H_hat_sup[:, :-1, :], H[:, 1:, :])

    def _discriminator_forward(self, X, T, Z, gamma=1.0):
        H = self.embedder(X, T).detach()
        E_hat = self.generator(Z, T).detach()
        H_hat = self.supervisor(E_hat, T).detach()
        Y_real = self.discriminator(H, T)
        Y_fake = self.discriminator(H_hat, T)
        Y_fake_e = self.discriminator(E_hat, T)
        D_loss_real = F.binary_cross_entropy_with_logits(Y_real, torch.ones_like(Y_real))
        D_loss_fake = F.binary_cross_entropy_with_logits(Y_fake, torch.zeros_like(Y_fake))
        D_loss_fake_e = F.binary_cross_entropy_with_logits(Y_fake_e, torch.zeros_like(Y_fake_e))
        return D_loss_real + D_loss_fake + gamma * D_loss_fake_e

    def _generator_forward(self, X, T, Z, gamma=1.0):
        H = self.embedder(X, T)
        H_hat_sup = self.supervisor(H, T)
        E_hat = self.generator(Z, T)
        H_hat = self.supervisor(E_hat, T)
        X_hat = self.recovery(H_hat, T)
        Y_fake = self.discriminator(H_hat, T)
        Y_fake_e = self.discriminator(E_hat, T)
        G_loss_U = F.binary_cross_entropy_with_logits(Y_fake, torch.ones_like(Y_fake))
        G_loss_U_e = F.binary_cross_entropy_with_logits(Y_fake_e, torch.ones_like(Y_fake_e))
        G_loss_S = F.mse_loss(H_hat_sup[:, :-1, :], H[:, 1:, :])
        G_loss_V1 = torch.mean(torch.abs(
            torch.sqrt(X_hat.var(dim=0, unbiased=False) + 1e-6) -
            torch.sqrt(X.var(dim=0, unbiased=False) + 1e-6)
        ))
        G_loss_V2 = torch.mean(torch.abs(X_hat.mean(dim=0) - X.mean(dim=0)))
        return G_loss_U + gamma * G_loss_U_e + 100 * torch.sqrt(G_loss_S) + 100 * (G_loss_V1 + G_loss_V2)

    def inference(self, Z, T):
        E_hat = self.generator(Z, T)
        H_hat = self.supervisor(E_hat, T)
        return self.recovery(H_hat, T)


class _WindowDataset(Dataset):
    def __init__(self, data):
        self.data = data  # (N, seq_len, feature_dim) tensor, already on target device

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def _train_timegan_torch(scaled_windows, window_size, epochs, device, dis_thresh=0.15,
                          batch_size=128, hidden_dim=24, num_layers=3, learning_rate=1e-3):
    """
    Trains TimeGANTorch on `device`, returns (model, args).

    NOTE on batching: uses drop_last=False. Many tickers, especially at
    window_size=60, will have far fewer than 128 valid windows -- dropping
    the last (only) batch would mean those tickers train on nothing. The
    sequence length T is rebuilt per-batch from the actual batch size, not a
    fixed args.batch_size list, for the same reason.
    """
    n_samples = scaled_windows.shape[0]
    eff_batch_size = min(batch_size, n_samples)
    args = types.SimpleNamespace(
        feature_dim=1, Z_dim=1, hidden_dim=hidden_dim, num_layers=num_layers,
        max_seq_len=window_size, batch_size=eff_batch_size, device=device,
    )
    model = TimeGANTorch(args).to(device)

    data_t = torch.tensor(scaled_windows, dtype=torch.float32, device=device)
    loader = DataLoader(_WindowDataset(data_t), batch_size=eff_batch_size, shuffle=True, drop_last=False)

    e_opt = torch.optim.Adam(model.embedder.parameters(), lr=learning_rate)
    r_opt = torch.optim.Adam(model.recovery.parameters(), lr=learning_rate)
    s_opt = torch.optim.Adam(model.supervisor.parameters(), lr=learning_rate)
    g_opt = torch.optim.Adam(model.generator.parameters(), lr=learning_rate)
    d_opt = torch.optim.Adam(model.discriminator.parameters(), lr=learning_rate)

    phase_epochs = max(1, epochs // 3)

    # Phase 1: embedding / autoencoder
    for _ in range(phase_epochs):
        for X_mb in loader:
            T_mb = [window_size] * X_mb.shape[0]
            model.zero_grad()
            E_loss, _, _ = model._recovery_forward(X_mb, T_mb)
            E_loss.backward()
            e_opt.step()
            r_opt.step()

    # Phase 2: supervised
    for _ in range(phase_epochs):
        for X_mb in loader:
            T_mb = [window_size] * X_mb.shape[0]
            model.zero_grad()
            S_loss = model._supervisor_forward(X_mb, T_mb)
            S_loss.backward()
            s_opt.step()

    # Phase 3: joint adversarial
    for _ in range(phase_epochs):
        for X_mb in loader:
            bs = X_mb.shape[0]
            T_mb = [window_size] * bs
            for _ in range(2):
                Z_mb = torch.rand((bs, window_size, args.Z_dim), device=device)
                model.zero_grad()
                G_loss = model._generator_forward(X_mb, T_mb, Z_mb)
                G_loss.backward()
                g_opt.step()
                s_opt.step()

                model.zero_grad()
                E_loss, _, _ = model._recovery_forward(X_mb, T_mb)
                E_loss.backward()
                e_opt.step()
                r_opt.step()

            Z_mb = torch.rand((bs, window_size, args.Z_dim), device=device)
            model.zero_grad()
            D_loss = model._discriminator_forward(X_mb, T_mb, Z_mb)
            if D_loss > dis_thresh:
                D_loss.backward()
                d_opt.step()

    return model, args


def _generate_timegan_torch(model, args, n_samples, window_size):
    model.eval()
    with torch.no_grad():
        Z = torch.rand((n_samples, window_size, args.Z_dim), device=args.device)
        T = [window_size] * n_samples
        X_hat = model.inference(Z, T)
    return X_hat.cpu().numpy()


def _train_single_ticker_torch(ticker, col_data, window_size, epochs, device_str):
    """Same contract as TimeGAN_tsgm._train_single_ticker, native-torch backend."""
    import torch as _torch

    def safe_eval(x):
        try:
            return eval(x, {"nan": np.nan})
        except Exception as e:
            print(f"Error evaluating: {x}, {e}")
            return x

    col = col_data.apply(lambda x: safe_eval(x) if isinstance(x, str) else x)

    valid_windows = []
    for w in col.dropna().tolist():
        arr = np.array(w, dtype=np.float32)
        if arr.ndim == 1 and arr.shape[0] == window_size and not np.isnan(arr).any():
            valid_windows.append(arr)

    if len(valid_windows) == 0:
        return {'ticker': ticker, 'data': None, 'status': 'skipped', 'windows': 0, 'elapsed': 0}

    windows = np.expand_dims(np.array(valid_windows), axis=-1)  # (N, window_size, 1)
    np.random.shuffle(windows)

    if len(windows) < 4:  # too few samples to form a meaningful training batch
        return {'ticker': ticker, 'data': None, 'status': 'skipped', 'windows': len(windows), 'elapsed': 0}

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(windows.reshape(-1, 1)).reshape(windows.shape)

    device = _torch.device(device_str)
    start = time.time()
    model, args = _train_timegan_torch(scaled, window_size, epochs, device)
    elapsed = (time.time() - start) / 60

    synthetic = _generate_timegan_torch(model, args, len(windows), window_size)
    synthetic_orig = scaler.inverse_transform(synthetic.reshape(-1, 1)).reshape(synthetic.shape)

    return {
        'ticker': ticker,
        'data': synthetic_orig.reshape(len(windows), window_size).tolist(),
        'status': 'completed',
        'windows': len(windows),
        'elapsed': elapsed,
    }


def generate_synthetic_timegan_paral_torch(
    sliced_data: pd.DataFrame,
    window_size: int = 20,
    epochs: int = 1000,
    filter_tickers: int = None,
    num_jobs: int = None,
) -> dict:
    """
    Drop-in, Keras-free replacement for
    TimeGAN_tsgm.generate_synthetic_timegan_paral. Same signature, same
    return contract: {ticker: [[window_size floats], ...]} in original scale.

    GPU note: defaults to num_jobs=1 when a GPU is detected. A single GPU
    gains nothing from thread-parallel ticker training (all threads contend
    for the same device), and it's the source of a class of hard-to-debug
    device/context bugs -- sequential-on-GPU is both simpler and, per the
    validate_timegan_gpu.py numbers already collected, expected to be far
    faster than CPU multithreaded anyway. CPU-only runs still default to
    (cpu_count - 1) threaded jobs, same as the tsgm version.
    """
    import torch as _torch
    from financial_time_series_generation.nodes.STS import load_tickers

    sliced_data = sliced_data.drop(columns=["Date", "Date_Sequence"], errors="ignore")

    if filter_tickers:
        tickers_file = (
            "data/05_synthetic_data/tickers.txt" if filter_tickers == 250
            else "data/05_synthetic_data/tickers_160.txt"
        )
        saved_tickers = load_tickers(tickers_file)
        cols = [c for c in sliced_data.columns if c in saved_tickers]
        sliced_data = sliced_data[cols]
        print(f"[TimeGAN-torch] Filtered to {len(cols)} tickers via {tickers_file}")

    device_str = "cuda" if _torch.cuda.is_available() else "cpu"
    if num_jobs is None:
        num_jobs = 1 if device_str == "cuda" else max(1, mp.cpu_count() - 1)

    n_cols = len(sliced_data.columns)
    print(f"[TimeGAN-torch] device={device_str}, {n_cols} tickers x {epochs} epochs "
          f"(~{max(1, epochs // 3)}/phase), num_jobs={num_jobs}")

    results_list = Parallel(n_jobs=num_jobs, verbose=10, backend='threading')(
        delayed(_train_single_ticker_torch)(ticker, sliced_data[ticker], window_size, epochs, device_str)
        for ticker in sliced_data.columns
    )

    results = {}
    completed = skipped = 0
    total_time = 0.0
    for result in results_list:
        if result['status'] == 'completed':
            results[result['ticker']] = result['data']
            completed += 1
            total_time += result['elapsed']
            print(f"[TimeGAN-torch] done {result['ticker']}: {result['windows']} windows, {result['elapsed']:.2f} min")
        else:
            skipped += 1
            print(f"[TimeGAN-torch] skip {result['ticker']}: {result['windows']} windows")

    print(f"\n[TimeGAN-torch] Completed: {completed}/{n_cols}, Skipped: {skipped}/{n_cols}, "
          f"Total: {total_time:.2f} min" +
          (f", avg/ticker: {total_time/completed:.2f} min" if completed else ""))
    return results
