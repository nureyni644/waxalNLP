"""
Module dataset — waxalNLP
Télécharge des exemples du dataset google/WaxalNLP via Polars (hf://).

> Note : Le Wolof (wol) n'est pas encore disponible dans ce dataset.
"""

import polars as pl

# ─── Configs disponibles dans google/WaxalNLP ───────────────────────────────

LANGUAGES = {
    "ach": {"name": "Acholi",           "tasks": ["asr", "tts"]},
    "aka": {"name": "Akan",             "tasks": ["asr"]},
    "amh": {"name": "Amharique",        "tasks": ["asr"]},
    "bau": {"name": "Bau Bidyogo",      "tasks": ["tts"]},
    "dag": {"name": "Dagbani",          "tasks": ["asr"]},
    "dga": {"name": "Dagaare",          "tasks": ["asr"]},
    "ewe": {"name": "Éwé",              "tasks": ["asr", "tts"]},
    "fat": {"name": "Fante",            "tasks": ["tts"]},
    "ful": {"name": "Fula/Peul",        "tasks": ["asr", "tts"]},
    "hau": {"name": "Haoussa",          "tasks": ["tts"]},
    "ibo": {"name": "Igbo",             "tasks": ["tts"]},
    "kik": {"name": "Kikuyu",           "tasks": ["tts"]},
    "kpo": {"name": "Kpelle",           "tasks": ["asr"]},
    "lin": {"name": "Lingala",          "tasks": ["asr"]},
    "lug": {"name": "Luganda",          "tasks": ["asr", "tts"]},
    "luo": {"name": "Luo",              "tasks": ["tts"]},
    "mas": {"name": "Maasaï",           "tasks": ["asr"]},
    "mlg": {"name": "Malgache",         "tasks": ["asr"]},
    "nyn": {"name": "Nyankolé",         "tasks": ["asr", "tts"]},
    "orm": {"name": "Oromo",            "tasks": ["asr"]},
    "pcm": {"name": "Pidgin Nigérian",  "tasks": ["tts"]},
    "sid": {"name": "Sidama",           "tasks": ["asr"]},
    "sna": {"name": "Shona",            "tasks": ["asr"]},
    "sog": {"name": "Sogdien",          "tasks": ["asr"]},
    "swa": {"name": "Swahili",          "tasks": ["tts"]},
    "tir": {"name": "Tigrigna",         "tasks": ["asr"]},
    "twi": {"name": "Twi",              "tasks": ["tts"]},
    "wal": {"name": "Wolaytta",         "tasks": ["asr"]},
    "wol": {"name": "Wolof",            "tasks": ["tts"]},
    "yor": {"name": "Yoruba",           "tasks": ["tts"]},
}

HF_BASE = "hf://datasets/google/WaxalNLP/"

ASR_SPLITS = {
    "train":      "data/ASR/{lang}/{lang}-train-*.parquet",
    "validation": "data/ASR/{lang}/{lang}-validation-00000.parquet",
    "test":       "data/ASR/{lang}/{lang}-test-00000.parquet",
    "unlabeled":  "data/ASR/{lang}/{lang}-unlabeled-*.parquet",
}

TTS_SPLITS = {
    "train":      "data/TTS/{lang}/{lang}-train-*.parquet",
    "validation": "data/TTS/{lang}/{lang}-validation-00000.parquet",
    "test":       "data/TTS/{lang}/{lang}-test-00000.parquet",
}


def list_languages() -> pl.DataFrame:
    """Retourne un DataFrame listant toutes les langues disponibles."""
    rows = [
        {"code": code, "nom": meta["name"], "tâches": ", ".join(meta["tasks"])}
        for code, meta in LANGUAGES.items()
    ]
    return pl.DataFrame(rows)


def load_examples(
    lang: str = "ach",
    task: str = "asr",
    split: str = "train",
    n: int = 100,
) -> pl.DataFrame:
    """
    Télécharge `n` exemples depuis google/WaxalNLP via Polars.

    Args:
        lang:  Code ISO de la langue (ex: 'ach', 'lug', 'ewe'…).
        task:  Tâche : 'asr' (audio→texte) ou 'tts' (texte→audio).
        split: Split : 'train', 'validation', 'test', 'unlabeled'.
        n:     Nombre d'exemples à charger.

    Returns:
        Un DataFrame Polars avec les données chargées.
    """
    if lang not in LANGUAGES:
        available = list(LANGUAGES.keys())
        raise ValueError(f"Langue '{lang}' non disponible. Choisir parmi : {available}")

    if task not in LANGUAGES[lang]["tasks"]:
        raise ValueError(
            f"Tâche '{task}' non disponible pour '{lang}'. "
            f"Disponible : {LANGUAGES[lang]['tasks']}"
        )

    splits_map = ASR_SPLITS if task == "asr" else TTS_SPLITS

    if split not in splits_map:
        raise ValueError(f"Split '{split}' invalide. Choisir parmi : {list(splits_map.keys())}")

    path = HF_BASE + splits_map[split].format(lang=lang)
    print(f"Chargement de {n} exemples — {LANGUAGES[lang]['name']} ({task.upper()}, {split})...")

    df = pl.read_parquet(path).head(n)

    print(f"{len(df)} exemples — colonnes : {df.columns}")
    return df


def save(df: pl.DataFrame, path: str = "data/examples.parquet") -> None:
    """Sauvegarde le DataFrame en format Parquet."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.write_parquet(path)
    print(f"Données sauvegardées dans '{path}'")


def load_local(path: str = "data/examples.parquet") -> pl.DataFrame:
    """Charge un fichier Parquet local en DataFrame Polars."""
    df = pl.read_parquet(path)
    print(f"{len(df)} exemples chargés depuis '{path}'")
    return df


if __name__ == "__main__":
    print("=== Langues disponibles ===")
    print(list_languages())
    print()
    df = load_examples(lang="wol", task="tts", split="train", n=10)

    print(df.head(3))
