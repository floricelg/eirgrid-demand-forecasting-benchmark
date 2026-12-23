
"""Fit on train; tune on tune only; calibrate on separate calibration; evaluate frozen test."""

import argparse
import json
import platform
import time

import numpy as np
import pandas as pd
import sklearn

from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import (
    audit,
    make_dataset,
    split_indices,
    HORIZONS,
    OUT,
    FEATURES,
    LAGS,
    HISTORY_LEN,
    HISTORY_STEP,
    HOLIDAYS_2025
)

TAUS = (0.5, 0.7, 0.9)


def classical_candidates(seed):
    return {
        'Ridge': [
            (
                dict(alpha=a),
                make_pipeline(
                    StandardScaler(),
                    Ridge(alpha=a)
                )
            )
            for a in [0.1, 10.0, 100.0]
        ],

        'Random Forest': [
            (
                dict(
                    n_estimators=100,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    max_features=0.8
                ),
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    max_features=0.8,
                    random_state=seed,
                    n_jobs=2
                )
            )
            for depth, leaf in [(10, 12), (18, 4)]
        ],

        'Gradient Boosting': [
            (
                dict(
                    max_iter=150,
                    learning_rate=0.05,
                    max_leaf_nodes=leaves,
                    l2_regularization=l2
                ),
                HistGradientBoostingRegressor(
                    max_iter=150,
                    learning_rate=0.05,
                    max_leaf_nodes=leaves,
                    l2_regularization=l2,
                    random_state=seed,
                    early_stopping=False
                )
            )
            for leaves, l2 in [(15, 1.0), (31, 2.0)]
        ]
    }


def lstm_fit_predict(d, sp, seed, epochs):

    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            'Install torch from requirements.txt '
            'or run --stage classical'
        ) from exc

    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    tr, va = sp['train'], sp['tune']

    # Standardize static features using training data only.
    xs = StandardScaler().fit(d['X'][tr])
    x = xs.transform(d['X']).astype('float32')

    # Standardize historical sequence and target.
    sm = float(d['seq'][tr].mean())
    ss = float(d['seq'][tr].std())

    mu = float(d['y'][tr].mean())
    sd = float(d['y'][tr].std())

    if min(ss, sd) <= 0:
        raise ValueError('Zero training variance')

    s = ((d['seq'] - sm) / ss).astype('float32')
    y = ((d['y'] - mu) / sd).astype('float32')

    X, S, Y = map(torch.from_numpy, (x, s, y))

    class Net(nn.Module):

        def __init__(self):
            super().__init__()

            self.rnn = nn.LSTM(
                input_size=1,
                hidden_size=32,
                batch_first=True
            )

            self.head = nn.Sequential(
                nn.Linear(32 + x.shape[1], 32),
                nn.ReLU(),
                nn.Dropout(0.10),
                nn.Linear(32, 1)
            )

        def forward(self, history, static):
            _, (h, _) = self.rnn(
                history.unsqueeze(-1)
            )

            combined = torch.cat(
                [h[-1], static],
                dim=1
            )

            return self.head(combined).squeeze(-1)

    model = Net()

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.0015,
        weight_decay=0.0001
    )

    rng = np.random.default_rng(seed)

    batch_size = 256
    patience = 6
    wait = 0

    best = float('inf')
    state = None

    logs = []
    start = time.perf_counter()

    def predict(indices):

        model.eval()

        with torch.no_grad():
            batches = np.array_split(
                indices,
                max(
                    1,
                    int(np.ceil(
                        len(indices) / batch_size
                    ))
                )
            )

            return np.concatenate([
                model(S[b], X[b]).cpu().numpy()
                for b in batches
            ])

    for epoch in range(1, epochs + 1):

        model.train()
        losses = []

        permutation = rng.permutation(tr)

        for k in range(
            0,
            len(permutation),
            batch_size
        ):

            b = permutation[k:k + batch_size]

            loss = torch.nn.functional.l1_loss(
                model(S[b], X[b]),
                Y[b]
            )

            opt.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            opt.step()

            losses.append(
                float(loss.detach()) * len(b)
            )

        val = float(
            np.mean(
                np.abs(predict(va) - y[va])
            ) * sd
        )

        logs.append({
            'epoch': epoch,
            'train_MAE_MW':
                sum(losses) / len(tr) * sd,
            'tune_MAE_MW': val
        })

        if val < best - 1e-5:

            best = val
            wait = 0
            best_epoch = epoch

            state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
            }

        else:
            wait += 1

        if wait >= patience:
            break

    if state is None:
        raise ValueError('LSTM training failed')

    model.load_state_dict(state)

    settings = {
        'hidden': 32,
        'layers': 1,
        'head_hidden': 32,
        'dropout': 0.10,
        'optimizer': 'AdamW',
        'lr': 0.0015,
        'weight_decay': 0.0001,
        'loss': 'MAE',
        'batch_size': batch_size,
        'patience': patience,
        'clip_norm': 1.0,
        'best_epoch': best_epoch,
        'epochs_run': len(logs),
        'best_tune_MAE': best,
        'seconds': time.perf_counter() - start,
        'parameters': sum(
            p.numel()
            for p in model.parameters()
        ),
        'torch': torch.__version__,
        'history_samples': HISTORY_LEN,
        'history_step_quarter_hours': HISTORY_STEP
    }

    predictions = {
        p: predict(sp[p]) * sd + mu
        for p in ['tune', 'calibration', 'test']
    }

    return predictions, settings, logs


def run(
    stage='all',
    seed=13,
    epochs=40,
    stride=1,
    latency=0
):

    tag = (
        'full'
        if stage in ('all', 'main')
        else stage
    )

    out = (
        OUT
        / f'{tag}_stride{stride}_latency{latency}'
        / f'seed_{seed}'
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    df = audit(out)

    if stage == 'audit':
        return

    if epochs < 1:
        raise ValueError('epochs must be positive')

    if stage in ('all', 'main'):
        import torch

    configs = {}
    split_rows = []
    tuning = []
    neural = []
    quantiles = []

    # Remove completion marker before fitting.
    (out / 'experiment_config.json').unlink(
        missing_ok=True
    )

    for label, h in HORIZONS.items():

        d = make_dataset(
            df,
            h,
            stride,
            latency
        )

        sp = split_indices(df, d)

        X, y = d['X'], d['y']
        tr, va = sp['train'], sp['tune']

        configs[label] = {}

        peak = float(
            np.quantile(y[tr], 0.9)
        )

        # Record chronological partitions.
        for p, ix in sp.items():

            split_rows.append({
                'horizon': label,
                'partition': p,
                'n': len(ix),

                'first_target_utc': str(
                    df.utc.iloc[
                        d['target'][ix[0]]
                    ]
                ),

                'last_target_utc': str(
                    df.utc.iloc[
                        d['target'][ix[-1]]
                    ]
                ),

                'first_origin_utc': str(
                    df.utc.iloc[
                        d['origin'][ix[0]]
                    ]
                ),

                'last_origin_utc': str(
                    df.utc.iloc[
                        d['origin'][ix[-1]]
                    ]
                )
            })

        # Causal seasonal baseline.
        predictions = {
            'Seasonal Naive': {
                p: d['baseline'][sp[p]]
                for p in [
                    'tune',
                    'calibration',
                    'test'
                ]
            }
        }

        configs[label]['Seasonal Naive'] = {
            'rule':
                'target - ceil((lead+latency)/672)*672'
        }

        # Classical models: tune parameters
        # exclusively on the tuning partition.
        for name, candidates in (
            classical_candidates(seed).items()
        ):

            best = float('inf')

            for params, model in candidates:

                model.fit(
                    X[tr],
                    y[tr]
                )

                v = model.predict(X[va])

                score = float(
                    np.mean(
                        np.abs(y[va] - v)
                    )
                )

                tuning.append({
                    'horizon': label,
                    'model': name,
                    'parameters': json.dumps(params),
                    'tune_MAE': score
                })

                if score < best:

                    best = score
                    chosen = model
                    chosen_params = params

            predictions[name] = {
                p: chosen.predict(X[sp[p]])
                for p in [
                    'tune',
                    'calibration',
                    'test'
                ]
            }

            configs[label][name] = {
                'selected_parameters':
                    chosen_params,

                'full_parameters': json.loads(
                    json.dumps(
                        chosen.get_params(),
                        default=str
                    )
                ),

                'tune_MAE': best,

                'selection':
                    'lowest MAE on tune; no refit'
            }

            print(
                f'{label} {name} '
                f'tune MAE={best:.2f}',
                flush=True
            )

        # Train and evaluate the temporal LSTM.
        if stage in ('all', 'main'):

            (
                predictions['LSTM'],
                settings,
                logs
            ) = lstm_fit_predict(
                d,
                sp,
                seed,
                epochs
            )

            configs[label]['LSTM'] = settings

            neural.extend([
                dict(horizon=label, **r)
                for r in logs
            ])

        parts = []

        # Quantile-specific residual calibration.
        for name, preds in predictions.items():

            # IMPORTANT:
            # Convert all predictions to float64
            # before calibration and CSV export.
            # Prevent float32 rounding errors,
            # particularly for LSTM predictions.
            preds = {
                p: np.asarray(
                    v,
                    dtype=np.float64
                )
                for p, v in preds.items()
            }

            # Estimate offsets exclusively from
            # the earlier calibration partition.
            resid = (
                y[sp['calibration']]
                - preds['calibration']
            )

            offsets = {
                tau: float(
                    np.quantile(resid, tau)
                )
                for tau in TAUS
            }

            for tau, delta in offsets.items():

                quantiles.append({
                    'horizon': label,
                    'model': name,
                    'tau': tau,
                    'offset_MW': delta,
                    'n_calibration': len(resid)
                })

            # Export predictions and quantiles.
            for p, pred in preds.items():

                ix = sp[p]

                rows = pd.DataFrame({

                    'horizon': label,
                    'lead_steps': h,
                    'model': name,
                    'seed': seed,
                    'partition': p,

                    'origin_utc':
                        df.utc.iloc[
                            d['origin'][ix]
                        ].to_numpy(),

                    'target_utc':
                        df.utc.iloc[
                            d['target'][ix]
                        ].to_numpy(),

                    'latest_observed_utc':
                        df.utc.iloc[
                            d['latest'][ix]
                        ].to_numpy(),

                    'baseline_source_utc':
                        df.utc.iloc[
                            d['baseline_idx'][ix]
                        ].to_numpy(),

                    'actual': y[ix],

                    'prediction': pred,

                    'baseline':
                        d['baseline'][ix],

                    'peak_threshold_MW': peak

                })

                for tau, delta in offsets.items():

                    rows[
                        f'q{int(tau * 100)}'
                    ] = pred + delta

                parts.append(rows)

        pd.concat(
            parts,
            ignore_index=True
        ).to_csv(
            out / f'predictions_{label}.csv',
            index=False
        )

        print(
            f'{label}: ' + ', '.join(
                f'{p}={len(ix)}'
                for p, ix in sp.items()
            ),
            flush=True
        )

    # Save experimental artifacts.
    pd.DataFrame(
        split_rows
    ).to_csv(
        out / 'split_counts.csv',
        index=False
    )

    pd.DataFrame(
        tuning
    ).to_csv(
        out / 'hyperparameter_search.csv',
        index=False
    )

    pd.DataFrame(
        quantiles
    ).to_csv(
        out / 'quantile_calibration.csv',
        index=False
    )

    if neural:

        pd.DataFrame(
            neural
        ).to_csv(
            out / 'neural_training_history.csv',
            index=False
        )

    configuration = {

        'stage': tag,
        'seed': seed,
        'stride': stride,

        'latency_steps': latency,
        'epochs_max': epochs,

        'horizons': HORIZONS,
        'features': FEATURES,
        'lags': LAGS,

        'holiday_dates':
            sorted(HOLIDAYS_2025),

        'split':
            'common target dates, 14d embargo: '
            'train / tune 35d / '
            'calibration 35d / test 56d',

        'assumption':
            'latency=0 assumes demand at origin '
            'is known; latency=1 is sensitivity',

        'risk':
            'additive residual calibration by tau; '
            'marginal, not fully conditional; '
            'no weather',

        'models': configs,

        'versions': {
            'python':
                platform.python_version(),

            'numpy':
                np.__version__,

            'pandas':
                pd.__version__,

            'sklearn':
                sklearn.__version__
        }
    }

    (
        out / 'experiment_config.json'
    ).write_text(
        json.dumps(
            configuration,
            indent=2
        )
    )

    return out


if __name__ == '__main__':

    p = argparse.ArgumentParser()

    p.add_argument(
        '--stage',
        choices=[
            'audit',
            'classical',
            'main',
            'all'
        ],
        default='all'
    )

    p.add_argument(
        '--seed',
        type=int,
        default=13
    )

    p.add_argument(
        '--epochs',
        type=int,
        default=40
    )

    p.add_argument(
        '--stride',
        type=int,
        default=1
    )

    p.add_argument(
        '--latency',
        type=int,
        choices=[0, 1],
        default=0
    )

    a = p.parse_args()

    run(
        a.stage,
        a.seed,
        a.epochs,
        a.stride,
        a.latency
    )
