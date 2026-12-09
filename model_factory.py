"""Construct the model without importing the local bytecode-only trainer."""

import inspect

from models.anomaly_model import HighwayAnomalyModel


def build_model(config):
    parameters = inspect.signature(HighwayAnomalyModel.__init__).parameters
    options = {key: value for key, value in config.items() if key in parameters}
    model = HighwayAnomalyModel(**options)
    model.frame_normal_prompts = tuple(config.get("frame_normal_prompts") or ())
    window = max(1, int(config.get("localization_smoothing_window", model.frame_smoothing_window)))
    model.localization_smoothing_window = window if window % 2 else window + 1
    return model
