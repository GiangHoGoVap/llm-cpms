from .features import FEATURE_REGISTRY, FEATURE_DESCRIPTIONS, DEFAULT_STATE_VARS
from .vector import StateBuilder

__all__ = [
    "FEATURE_REGISTRY",
    "FEATURE_DESCRIPTIONS",
    "DEFAULT_STATE_VARS",
    "StateBuilder",
    "add_custom_feature",
]


def add_custom_feature(name: str, fn, description: str) -> None:
    """Register a new state feature at runtime (used by the LLM state
    definition module, Section 3.4.2)."""
    FEATURE_REGISTRY[name] = fn
    FEATURE_DESCRIPTIONS[name] = description
