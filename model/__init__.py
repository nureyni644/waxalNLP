"""
waxalNLP — model package
Architecture TTS légère avec Grouped Query Attention (GQA).
"""

from .config import WaxalTTSConfig
from .tts_model import WaxalTTS
from .attention import GroupedQueryAttention

__all__ = ["WaxalTTSConfig", "WaxalTTS", "GroupedQueryAttention"]
