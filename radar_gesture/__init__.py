"""Doppler-only radar gesture model: pretrained ResNet-18 encoder (SimCLR on SensDS), fine-tuning and inference."""
from .data import Dataset, prepare_arrays, prepare_dataset
from .infer import StreamingPredictor, predict_clip, predict_proba
from .model import GestureModel, load_encoder, load_model, save_model
from .preprocess import clip_to_image, raw_to_rdm_db
from .train import evaluate, finetune

__all__ = ["Dataset", "prepare_arrays", "prepare_dataset", "finetune", "evaluate", "save_model", "load_model",
           "load_encoder", "predict_clip", "predict_proba", "StreamingPredictor", "clip_to_image", "raw_to_rdm_db",
           "GestureModel"]
__version__ = "1.0.0"
