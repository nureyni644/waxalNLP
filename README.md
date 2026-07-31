# Installer les dépendances
uv sync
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
# Entraîner le tokenizer BPE (après téléchargement des données)
uv run python tokenizer/train_tokenizer.py --parquet_dir data/ --vocab_size 16000