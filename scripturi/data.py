
"""EirGrid: causal, common-target direct forecasting in UTC."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'date'
OUT = ROOT / 'rezultate'

HORIZONS = {
    '24h': 96,
    '7d': 672,
    '14d': 1344
}

DAY = 96
WEEK = 672

LAGS = [
    0, 1, 4, 96, 192, 672
]

HISTORY_LEN = 48
HISTORY_STEP = 4

FEATURES = [f'lag_{k}' for k in LAGS] + [
    'mean_96',
    'mean_672',
    'std_96',
    'seasonal_naive',
    'target_hour_sin',
    'target_hour_cos',
    'target_week_sin',
    'target_week_cos',
    'target_year_sin',
    'target_year_cos',
    'target_weekend',
    'target_holiday_2025'
]

# Republic of Ireland public holidays in 2025.
# Calendar information is known in advance.

HOLIDAYS_2025 = {
    '2025-01-01',
    '2025-02-03',
    '2025-03-17',
    '2025-04-21',
    '2025-05-05',
    '2025-06-02',
    '2025-08-04',
    '2025-10-27',
    '2025-12-25',
    '2025-12-26'
}

EXPECTED_SHA256 = (
    '11eec44649426878e850f23949e3cbef938'
    '8252313062ab98a719dc405ceb6cc'
)


def load():

    paths = sorted(DATA.glob('*.xlsx'))

    if len(paths) != 1:
        raise ValueError(
            f'Expected exactly one workbook: {paths}'
        )

    path = paths[0]

    sha = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if sha != EXPECTED_SHA256:
        raise ValueError(
            'Workbook differs from the verified '
            '2025 source. Check provenance.'
        )

    df = pd.read_excel(
        path,
        sheet_name='System Data',
        usecols=[
            'DateTime',
            'GMT Offset',
            'IE Demand'
        ]
    )

    dt = pd.to_datetime(
        df.DateTime,
        errors='coerce'
    )

    demand = pd.to_numeric(
        df['IE Demand'],
        errors='coerce'
    )

    offset = pd.to_numeric(
        df['GMT Offset'],
        errors='coerce'
    )

    if (
        dt.isna().any()
        or demand.isna().any()
        or offset.isna().any()
        or (demand <= 0).any()
    ):
        raise ValueError('Invalid data')

    if not set(offset.unique()).issubset(
        {0, 1, -1}
    ):
        raise ValueError('Unexpected offsets')

    # Convert local timestamps to UTC.

    utc = dt - pd.to_timedelta(
        offset,
        unit='h'
    )

    ordered = (
        pd.DataFrame({
            'utc': utc,
            'demand': demand
        })
        .sort_values('utc')
        .reset_index(drop=True)
    )

    if (

        len(ordered) != 35040

        or ordered.utc.duplicated().any()

        or not ordered.utc.diff()
        .dropna()
        .eq(pd.Timedelta(minutes=15))
        .all()

    ):
        raise ValueError(
            'Unexpected size, duplicate '
            'timestamps or gaps'
        )

    return ordered, path


def audit(out=OUT):

    df, path = load()

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {

        'file': path.name,

        'sha256': EXPECTED_SHA256,

        'rows': len(df),

        'start_utc': str(
            df.utc.min()
        ),

        'end_utc': str(
            df.utc.max()
        ),

        'missing_demand': int(
            df.demand.isna().sum()
        ),

        'quarter_hourly_utc': True,

        'minimum_demand': float(
            df.demand.min()
        ),

        'maximum_demand': float(
            df.demand.max()
        ),

        'mean_demand': float(
            df.demand.mean()
        )
    }

    (out / 'data_audit.json').write_text(
        json.dumps(
            report,
            indent=2
        )
    )

    print(
        json.dumps(
            report,
            indent=2
        ),
        flush=True
    )

    return df


def baseline_indices(
    targets,
    horizon,
    latency=0
):

    # Latest matching weekly UTC observation
    # available at forecast issuance.
    #
    # No future observations are permitted.

    seasonal_steps = (
        (horizon + latency + WEEK - 1)
        // WEEK
    ) * WEEK

    return targets - seasonal_steps


def make_dataset(
    df,
    horizon,
    stride=1,
    latency=0
):

    if (
        stride < 1
        or DAY % stride
        or latency not in (0, 1)
    ):
        raise ValueError(
            'Bad stride or latency'
        )

    v = df.demand.to_numpy(
        dtype=float
    )

    # Common UTC target grid.
    # All horizons have identical test targets.

    start = (
        max(LAGS)
        + max(HORIZONS.values())
        + latency
    )

    targets = np.arange(
        ((start + stride - 1) // stride)
        * stride,
        len(v),
        stride
    )

    # Forecast issuance and latest
    # available observation.

    origins = targets - horizon
    latest = origins - latency

    # Causal seasonal naive benchmark.

    bi = baseline_indices(
        targets,
        horizon,
        latency
    )

    if (
        np.any(bi > latest)
        or np.any(bi < 0)
    ):
        raise ValueError(
            'Invalid baseline lineage'
        )

    # Historical rolling windows.

    windows96 = (
        np.lib.stride_tricks
        .sliding_window_view(v, 96)
        [latest - 95]
    )

    windows672 = (
        np.lib.stride_tricks
        .sliding_window_view(v, 672)
        [latest - 671]
    )

    # Target calendar information is known
    # before forecast issuance.
    #
    # Forecast horizons are defined in UTC,
    # calendar features in Irish local time.

    local = (
        pd.DatetimeIndex(
            df.utc.iloc[targets]
        )
        .tz_localize('UTC')
        .tz_convert('Europe/Dublin')
    )

    hour = np.asarray(
        local.hour + local.minute / 60.0
    )

    week = np.asarray(
        local.dayofweek + hour / 24.0
    )

    year = np.asarray(
        local.dayofyear - 1 + hour / 24.0
    )

    # Cyclical calendar encoding.

    calendar = [

        np.sin(
            2 * np.pi * hour / 24
        ),

        np.cos(
            2 * np.pi * hour / 24
        ),

        np.sin(
            2 * np.pi * week / 7
        ),

        np.cos(
            2 * np.pi * week / 7
        ),

        np.sin(
            2 * np.pi * year / 365
        ),

        np.cos(
            2 * np.pi * year / 365
        ),

        np.asarray(
            local.dayofweek >= 5,
            dtype=float
        ),

        np.asarray(
            local.strftime(
                '%Y-%m-%d'
            ).isin(HOLIDAYS_2025),
            dtype=float
        )
    ]

    # Static model features.

    X = np.column_stack(

        [v[latest - k] for k in LAGS]

        + [

            windows96.mean(axis=1),

            windows672.mean(axis=1),

            windows96.std(axis=1),

            v[bi]
        ]

        + calendar
    )

    # Genuine chronological LSTM sequence:
    # 48 hourly-spaced historical observations,
    # ordered from oldest to newest.

    sequence_offsets = (

        np.arange(
            HISTORY_LEN - 1,
            -1,
            -1
        )

        * HISTORY_STEP
    )

    seq = v[
        latest[:, None] - sequence_offsets
    ].astype('float32')

    return {

        'X': X,

        'seq': seq,

        'y': v[targets],

        'baseline': v[bi],

        'origin': origins,

        'target': targets,

        'baseline_idx': bi,

        'latest': latest
    }


def split_indices(df, d):

    # IMPORTANT CORRECTION:
    #
    # The embargo must account for both the
    # longest forecast horizon and the
    # observation availability latency.
    #
    # latency=0: 14-day embargo
    # latency=1: 14-day + 15-minute embargo

    latency = int(
        d['origin'][0]
        - d['latest'][0]
    )

    embargo = (
        max(HORIZONS.values())
        + latency
    )

    # Common 56-day test period.

    test_start = len(df) - 56 * DAY

    # Separate 35-day calibration period.

    cal_end = test_start - embargo

    cal_start = cal_end - 35 * DAY

    # Separate 35-day tuning period.

    tune_end = cal_start - embargo

    tune_start = tune_end - 35 * DAY

    # Training period ends before tuning,
    # including the full temporal embargo.

    train_end = tune_start - embargo

    t = d['target']

    splits = {

        'train': np.flatnonzero(
            t < train_end
        ),

        'tune': np.flatnonzero(

            (t >= tune_start)

            & (t < tune_end)
        ),

        'calibration': np.flatnonzero(

            (t >= cal_start)

            & (t < cal_end)
        ),

        'test': np.flatnonzero(
            t >= test_start
        )
    }

    # Strict chronological validation.
    # Previous partition labels must
    # precede the latest observable time
    # of the following partition.

    partitions = list(splits)

    for a, b in zip(

        partitions[:-1],

        partitions[1:]

    ):

        if (
            not len(splits[a])
            or not len(splits[b])
        ):
            raise ValueError(
                'Empty partition'
            )

        if (

            t[splits[a][-1]]

            >= d['latest'][splits[b][0]]

        ):
            raise ValueError(
                'Temporal embargo violation'
            )

    return splits
