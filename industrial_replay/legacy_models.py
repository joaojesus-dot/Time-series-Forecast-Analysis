"""CPU adapters to the recovered Stage 3 model implementations.

The fixed SES/Holt paths and architecture selectors are reused unchanged.
ARIMA/AutoETS and the neural models use the same backend classes and settings
as Stage 3, with an explicit CPU trainer and a train-only fit. This adapter
replaces the retrospective orchestration, not the forecasting algorithms.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import warnings
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from .core import Forecast, Observation, Protocol


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    settings: dict[str, Any]


def legacy_root() -> Path:
    import python_scripts
    return Path(python_scripts.__file__).resolve().parent.parent


def historical_specs(max_steps: int = 5000) -> list[ModelSpec]:
    from python_scripts.models.mlp import select_hidden_units
    from python_scripts.models.lstm import select_lstm_hidden_size, select_lstm_decoder_hidden_size
    config = json.loads((legacy_root() / 'python_scripts/config/boiler_forecasting.json').read_text())
    stages = config['stages']
    base = config['univariate']
    arima = base['arima']
    specs = [ModelSpec('arima', 'arima', {
        'order': arima['order'], 'seasonal_order': arima['seasonal_order'],
        'season_length': arima['season_length'], 'method': arima['method'],
    }), ModelSpec('ses', 'ses', {'alpha': 0.5}),
        ModelSpec('holt', 'holt', {'alpha': 0.5, 'beta': 0.1}),
        ModelSpec('auto_ets', 'auto_ets', {'model': stages['stage_3_univariate_exponential_smoothing_3min']['exponential_smoothing_settings']['ets_model'], 'season_length': 1})]
    lookback = 6  # Stage 3 three-minute lookback at the sample's 30-second cadence.
    cpu = {'max_steps': max_steps, 'min_steps': max_steps, 'batch_size': 1,
           'windows_batch_size': 128, 'inference_windows_batch_size': 128,
           'accelerator': 'cpu', 'devices': 1, 'precision': '32-true',
           'random_seed': 42, 'scaler_type': 'identity', 'deterministic': True,
           'dataloader_kwargs': {'num_workers': 0, 'pin_memory': False},
           'logger': False, 'enable_checkpointing': False,
           'enable_model_summary': False, 'enable_progress_bar': False,
           'val_check_steps': max_steps, 'num_lr_decays': 0}
    for family, stage_name, settings_key in (
            ('mlp', 'stage_3_univariate_mlp_3min', 'mlp_settings'),
            ('lstm', 'stage_3_univariate_lstm_3min', 'lstm_settings')):
        stage = stages[stage_name][settings_key]
        local = {**base[family], **stage, **stage['candidate_settings']['30s_d0_smooth_none']}
        rate = local['learning_rate_init']
        for variant in stage['model_variants']:
            selected = {**local, **variant}
            if family == 'mlp':
                width = select_hidden_units(lookback, selected)
                name = f'mlp_{width}'
                architecture = {'num_layers': selected['num_layers'], 'hidden_size': width}
            else:
                width = select_lstm_hidden_size(lookback, selected)
                layers = selected['encoder_n_layers']
                name = f'lstm_{layers}'
                architecture = {'h_train': 1, 'encoder_n_layers': layers,
                                'encoder_hidden_size': width, 'encoder_bias': True,
                                'encoder_dropout': 0.0,
                                'decoder_hidden_size': select_lstm_decoder_hidden_size(width, selected),
                                'decoder_layers': selected['decoder_layers'],
                                'exclude_insample_y': False, 'recurrent': False}
            specs.append(ModelSpec(name, family, {**cpu, **architecture,
                'learning_rate': rate, 'historical_variant': variant['name']}))
    return specs


def configure_cpu(threads: int = 1) -> dict:
    import torch
    if threads < 1:
        raise ValueError('CPU threads must be positive.')
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != threads:
        torch.set_num_interop_threads(threads)
    torch.use_deterministic_algorithms(True)
    if torch.version.cuda is not None:
        raise RuntimeError('Use the CPU-only Torch distribution for this comparison.')
    logging.getLogger('lightning.pytorch').setLevel(logging.ERROR)
    logging.getLogger('lightning').setLevel(logging.ERROR)
    logging.getLogger('lightning_fabric').setLevel(logging.ERROR)
    logging.getLogger('pytorch_lightning').setLevel(logging.ERROR)
    return {'torch_version': torch.__version__, 'torch_cuda_build': torch.version.cuda,
            'torch_threads': torch.get_num_threads(), 'device': 'cpu'}


class FittedForecaster:
    def __init__(self, spec: ModelSpec, protocol: Protocol, training: list[Observation]):
        import numpy as np
        self.spec, self.protocol = spec, protocol
        self.lookback = 6
        if protocol.step_seconds != 30 or protocol.horizon_seconds != 180:
            raise ValueError('These historical adapters require the declared 30 s / 3 min protocol.')
        if not training or any(row.at >= protocol.train_end for row in training):
            raise ValueError('Model fitting accepts training timestamps only.')
        if any(row.value_c is None for row in training):
            raise ValueError('Training gaps need an explicit training-data policy; no implicit imputation is allowed.')
        self.training_end_at = training[-1].at
        self.training_rows = len(training)
        self.training_sha256 = hashlib.sha256(json.dumps(
            [(row.at.isoformat(), row.value_c) for row in training]).encode()).hexdigest()
        values = np.array([row.value_c for row in training], dtype=np.float64)
        self.center, self.scale = float(values.mean()), float(values.std())
        if self.scale == 0:
            self.scale = 1.
        self.warnings: set[str] = set()
        started = time.perf_counter()
        self.backend = None
        self.completed_optimizer_steps = 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if spec.family == 'arima':
                from statsforecast.models import ARIMA
                p, d, q = spec.settings['order']
                self.backend = ARIMA(order=(p, d, q),
                    seasonal_order=tuple(spec.settings['seasonal_order']),
                    season_length=spec.settings['season_length'],
                    method=spec.settings['method'], include_mean=d == 0,
                    include_drift=d == 1, alias=spec.name).fit(values)
            elif spec.family == 'auto_ets':
                from statsforecast.models import AutoETS
                self.backend = AutoETS(**spec.settings, alias=spec.name).fit(values)
            elif spec.family in ('mlp', 'lstm'):
                import pandas as pd
                from neuralforecast import NeuralForecast
                from neuralforecast.models import MLP, LSTM
                kwargs = {key: value for key, value in spec.settings.items() if key != 'historical_variant'}
                model = (MLP if spec.family == 'mlp' else LSTM)(
                    h=6, input_size=self.lookback, alias=spec.name, **kwargs)
                self.backend = NeuralForecast(models=[model], freq='30s')
                frame = pd.DataFrame({'unique_id': 'sensor',
                    'ds': [row.at.replace(tzinfo=None) for row in training],
                    'y': (values - self.center) / self.scale})
                self.backend.fit(df=frame, val_size=0, verbose=False)
                if {parameter.device.type for parameter in self.backend.models[0].parameters()} != {'cpu'}:
                    raise RuntimeError('Neural parameters were not all fitted on CPU.')
                trajectory = self.backend.models[0].train_trajectories
                self.completed_optimizer_steps = int(trajectory[-1][0]) + 1 if trajectory else 0
                if self.completed_optimizer_steps != spec.settings['max_steps']:
                    raise RuntimeError('The declared optimizer step budget was not completed.')
            elif spec.family not in ('ses', 'holt'):
                raise ValueError(f'Unknown family: {spec.family}')
            self.warnings.update(str(item.message) for item in caught)
        self.fit_seconds = time.perf_counter() - started
        self.prediction_seconds: list[float] = []

    def forecast(self, history: list[Observation]) -> float | None:
        """Consume an already-truncated, contiguous prefix ending at the issue time."""
        import numpy as np
        if len(history) < self.lookback or history[-1].at < self.protocol.train_end:
            return None
        if any(row.value_c is None for row in history):
            raise ValueError('Forecast history must contain consecutive valid readings.')
        started = time.perf_counter()
        values = np.array([row.value_c for row in history], dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            if self.spec.family in ('arima', 'auto_ets'):
                # StatsForecast forward applies the train-fitted coefficients to
                # the new prefix; it updates filtering states without searching
                # for new coefficients or selecting an order on validation/test.
                value = float(self.backend.forward(y=values, h=6)['mean'][-1])
            elif self.spec.family in ('ses', 'holt'):
                from python_scripts.models.ets import ses_fixed_forecast_path, holt_fixed_forecast_path
                path = (ses_fixed_forecast_path(values, 6, self.spec.settings['alpha'])
                        if self.spec.family == 'ses' else
                        holt_fixed_forecast_path(values, 6, self.spec.settings['alpha'], self.spec.settings['beta']))
                value = float(path[-1])
            else:
                import pandas as pd
                context = history[-self.lookback:]
                frame = pd.DataFrame({'unique_id': 'sensor',
                    'ds': [row.at.replace(tzinfo=None) for row in context],
                    'y': [(row.value_c - self.center) / self.scale for row in context]})
                predicted = self.backend.predict(df=frame, verbose=False)
                target = history[-1].at + timedelta(seconds=self.protocol.horizon_seconds)
                selected = predicted.loc[predicted['ds'] == target.replace(tzinfo=None), self.spec.name]
                if len(selected) != 1:
                    raise ValueError('The neural forecast did not contain the exact three-minute target.')
                value = float(selected.iloc[0]) * self.scale + self.center
            self.warnings.update(str(item.message) for item in caught)
        self.prediction_seconds.append(time.perf_counter() - started)
        if not math.isfinite(value):
            raise ValueError('A historical model produced a non-finite prediction.')
        return value

    def metadata(self) -> dict:
        import numpy as np
        return {'name': self.spec.name, 'family': self.spec.family, 'settings': self.spec.settings,
                'training_last_timestamp': self.training_end_at.isoformat(), 'training_rows': self.training_rows,
                'training_sha256': self.training_sha256,
                'train_center_c': self.center, 'train_scale_c': self.scale,
                'fit_seconds': self.fit_seconds,
                'completed_optimizer_steps': self.completed_optimizer_steps,
                'prediction_seconds_total': sum(self.prediction_seconds),
                'prediction_seconds_p50': float(np.quantile(self.prediction_seconds, .5)),
                'prediction_seconds_p95': float(np.quantile(self.prediction_seconds, .95)),
                'warnings': sorted(self.warnings)}


def history_at(observations: list[Observation], index: int) -> list[Observation]:
    """A gap discards pre-gap context; future rows are never read."""
    if observations[index].value_c is None:
        return []
    start = index
    while start > 0 and observations[start-1].value_c is not None:
        start -= 1
    return observations[start:index+1]


def issue_at(model: FittedForecaster, observations: list[Observation], index: int) -> Forecast | None:
    history = history_at(observations, index)
    value = model.forecast(history) if history else None
    if value is None:
        return None
    return Forecast(observations[index].at,
                    observations[index].at + timedelta(seconds=model.protocol.horizon_seconds), value)


def issue_stream(model: FittedForecaster, observations: list[Observation]) -> list[Forecast]:
    forecasts = []
    for index, row in enumerate(observations):
        if row.at < model.protocol.train_end:
            continue
        forecast = issue_at(model, observations, index)
        if forecast is not None:
            forecasts.append(forecast)
    return forecasts
