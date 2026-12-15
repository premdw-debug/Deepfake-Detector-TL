"""Convenience loaders for the two configured models."""
from config.settings import SETTINGS
from models.classifier import DeepfakeClassifier, get_classifier


def load_primary(device: str | None = None) -> DeepfakeClassifier:
    return get_classifier(SETTINGS.primary_model_id, SETTINGS.primary_revision, device)


def load_secondary(device: str | None = None) -> DeepfakeClassifier:
    return get_classifier(SETTINGS.secondary_model_id, SETTINGS.secondary_revision, device)
