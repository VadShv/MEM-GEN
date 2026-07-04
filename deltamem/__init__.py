"""ΔMEM-GEN — прототип архитектуры дифференциальной памяти с delta-генерацией токенов."""
from .config import DeltaMemConfig
from .base_model import TinyTransformer
from .fast_buffer import FastBuffer
from .episodic_memory import EpisodicSlotMemory
from .semantic_core import SemanticCore
from .delta_generator import DeltaMemGenerator, StepTrace

__all__ = [
    "DeltaMemConfig",
    "TinyTransformer",
    "FastBuffer",
    "EpisodicSlotMemory",
    "SemanticCore",
    "DeltaMemGenerator",
    "StepTrace",
]
