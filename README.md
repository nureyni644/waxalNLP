# Installer les dépendances
uv sync

# Architecture du modèle
Le modèle suit une architecture TTS de type FastSpeech2, non autorégressive.

```mermaid
flowchart LR
	A["Entrée texte\nTokens (B, T_text)"] --> B

	subgraph ENC["1. TextEncoder"]
		direction TB
		B["TokenEmbedding\n+ scaling sqrt(d_model)"] --> C["RoPE cache\ncos/sin"]
		C --> D["8 x EncoderLayer"]

		subgraph EL["EncoderLayer"]
			direction TB
			D1["RMSNorm"] --> D2["GQA self-attention\n4 Q heads / 2 KV heads\nRoPE activée"]
			D2 --> D3["Residual"]
			D3 --> D4["RMSNorm"]
			D4 --> D5["SwiGLU FFN\n(d_model -> ffn_dim -> d_model)"]
			D5 --> D6["Residual"]
		end
	end

	D --> E["enc_out\n(B, T_text, d_model)"]

	E --> F

	subgraph VA["2. Variance Adaptor"]
		direction TB
		F["DurationPredictor\nConv1D + ReLU + LN + Dropout x2\nlog_d_pred"] --> G["LengthRegulator\nExpansion temporelle"]
		G --> H["PitchPredictor\npitch_pred"]
		H --> I["Pitch Embedding\nQuantification en bins"]
		I --> J["EnergyPredictor\nenergy_pred"]
		J --> K["Energy Embedding\nQuantification en bins"]
		K --> L["mel_hidden\n(B, T_mel, d_model)"]
	end

	E --> M
	L --> M

	subgraph DEC["3. MelDecoder"]
		direction TB
		M["RoPE cache mel\ncos/sin"] --> N["8 x DecoderLayer"]

		subgraph DL["DecoderLayer"]
			direction TB
			N1["RMSNorm"] --> N2["GQA self-attention\nsur frames mel\nRoPE activée"]
			N2 --> N3["Residual"]
			N3 --> N4["RMSNorm"]
			N4 --> N5["GQA cross-attention\ncontext = enc_out\nRoPE désactivée"]
			N5 --> N6["Residual"]
			N6 --> N7["RMSNorm"]
			N7 --> N8["SwiGLU FFN"]
			N8 --> N9["Residual"]
		end
	end

	N --> O["dec_out\n(B, T_mel, d_model)"]
	O --> P["Linear\nd_model -> n_mels"]
	P --> Q["mel_before\n(B, T_mel, 80)"]

	subgraph PN["4. Postnet CNN"]
		direction TB
		Q --> R["5 x Conv1D"]
		R --> S["BN + Tanh\nsur les 4 premières couches"]
		S --> T["Residual add"]
	end

	Q --> T
	T --> U["mel_after\n(B, T_mel, 80)\nSortie finale"]

	Q --> V["Loss mel_before"]
	U --> W["Loss mel_after"]
	F --> X["Loss duration"]
	H --> Y["Loss pitch"]
	J --> Z["Loss energy"]
```

### Détail des blocs

- TextEncoder: transforme les tokens en représentations contextuelles avec embedding, RoPE, attention GQA et FFN SwiGLU.
- Variance Adaptor: prédit les durées, étend la séquence vers le domaine mel, puis ajoute le pitch et l’énergie via des embeddings discrets.
- MelDecoder: reconstruit des features mel avec self-attention sur les frames puis cross-attention sur l’encodeur texte.
- Postnet CNN: affine le spectrogramme brut par un résidu convolutionnel avant la sortie finale.

# Lancer les tests
uv run python -m pytest tests/ -v
# Télécharger le dataset
uv run python dataset.py download --lang wol --task tts --split train --n 100
# Télécharger le dataset complet (Wolof TTS train)
uv run python main.py download --lang wol --task tts --split train
# → sauvegardé dans : data/wol_tts_train.parquet

# Télécharger seulement 200 exemples
uv run python main.py download --lang wol --task tts --split train --n 200
# → sauvegardé dans : data/wol_tts_train_n200.parquet

# Entraîner (données dummy incluses)
uv run python train.py --epochs 5 --batch_size 4
# Synthèse (modèle non entraîné = bruit, normal)
uv run python inference.py --text "bonjour le monde" --output out.wav
# Synthèse avec audio de référence sauvegardé à côté de la prédiction
uv run python inference.py --text "bonjour le monde" --reference_audio sample.wav --output out.wav
# Entraîner le tokenizer BPE (après téléchargement des données)
uv run python tokenizer/train_tokenizer.py --parquet_dir data/ --vocab_size 16000

Tensorboard:
# Lancer le serveur TensorBoard
uv run tensorboard --logdir=runs/
# Ouvrir http://localhost:6006/ dans votre navigateur.
<!--  -->