"""KnowCap: joint choice of a model and of whether to give it the retrieved document."""
from .data import Setting, load_setting
from .decision import choose_always_load, choose_fixed, choose_joint, choose_model_first
from .estimator import KnowCap

__all__ = ["KnowCap", "Setting", "load_setting", "choose_joint", "choose_model_first", "choose_always_load", "choose_fixed"]
