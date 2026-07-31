"""
WaxalTTSConfig — hyperparamètres du modèle TTS.

Architecture : FastSpeech2-style non-autorégressif
  • Encodeur texte  : 8 couches, GQA (4Q / 2KV)
  • Variance Adaptor : duration, pitch, energy
  • Décodeur mel    : 8 couches, GQA (4Q / 2KV) + cross-attention
  • Postnet CNN     : 5 couches conv 1D
  • Sortie           : 80 bandes mel

Cible : ~31–35M paramètres, 100 % CPU, 16 Go RAM.
"""

from dataclasses import dataclass, field


@dataclass
class WaxalTTSConfig:
    # ── Vocabulaire & tokenizer ───────────────────────────────────────────────
    vocab_size: int = 16_000          # taille du vocab BPE SentencePiece
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2

    # ── Dimensions principales ────────────────────────────────────────────────
    d_model: int = 256                # dimension des embeddings / hidden states
    ffn_dim: int = 1024               # dimension interne du SwiGLU FFN
    dropout: float = 0.1

    # ── Encodeur texte ────────────────────────────────────────────────────────
    enc_layers: int = 8
    enc_n_heads: int = 4              # têtes Q
    enc_n_kv_heads: int = 2          # têtes K/V  (GQA ratio 2:1)
    max_text_len: int = 256

    # ── Décodeur mel ──────────────────────────────────────────────────────────
    dec_layers: int = 8
    dec_n_heads: int = 4
    dec_n_kv_heads: int = 2
    max_mel_len: int = 1_000

    # ── Spectrogramme mel ─────────────────────────────────────────────────────
    n_mels: int = 80

    # ── RoPE ─────────────────────────────────────────────────────────────────
    rope_theta: float = 10_000.0

    # ── Variance Adaptor ──────────────────────────────────────────────────────
    var_kernel_size: int = 3          # taille des noyaux conv dans les predictors
    var_filter_size: int = 256        # canaux conv dans les predictors

    # ── Postnet ───────────────────────────────────────────────────────────────
    postnet_channels: int = 256
    postnet_kernel_size: int = 5
    postnet_layers: int = 5

    @property
    def head_dim(self) -> int:
        """Dimension de chaque tête d'attention."""
        assert self.d_model % self.enc_n_heads == 0, (
            f"d_model ({self.d_model}) doit être divisible par enc_n_heads ({self.enc_n_heads})"
        )
        return self.d_model // self.enc_n_heads
