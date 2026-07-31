"""
Module dataset — waxalNLP
Télécharge des exemples du dataset google/WaxalNLP via Polars (hf://).

> Note : Le Wolof (wol) n'est pas encore disponible dans ce dataset.
"""

import polars as pl
from tqdm import tqdm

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
    n: int | None = None,
    chunk_size: int = 500,
    output_path: str | None = None,
) -> pl.DataFrame | int:
    """
    Télécharge des exemples depuis google/WaxalNLP via Polars.

    Deux modes :
      • output_path=None  → charge tout en RAM et retourne un DataFrame
        (adapté aux petits datasets ou quand n est petit).
      • output_path="…"   → télécharge par chunks de `chunk_size` lignes
        et écrit directement sur disque. Retourne le nombre total de lignes.
        Cela évite de charger tout le dataset audio en mémoire.

    Args:
        lang:        Code ISO de la langue (ex: 'ach', 'lug', 'ewe'…).
        task:        Tâche : 'asr' (audio→texte) ou 'tts' (texte→audio).
        split:       Split : 'train', 'validation', 'test', 'unlabeled'.
        n:           Nombre d'exemples à charger. Si None → dataset complet.
        chunk_size:  Nombre de lignes par chunk (mode streaming sur disque).
        output_path: Chemin de sauvegarde. Si fourni, écrit par chunks sur disque.

    Returns:
        DataFrame (si output_path is None) ou nombre de lignes (si output_path).
    """
    import os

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
    label = f"{n} exemples" if n is not None else "dataset complet"

    scan = pl.scan_parquet(path)
    query = scan.head(n) if n is not None else scan

    desc = f"{LANGUAGES[lang]['name']} | {task.upper()} | {split} ({label})"
    print(f"  ⏳ Téléchargement en cours… (connexion HuggingFace, patientez)")

    if output_path is not None:
        # ── Mode streaming sur disque — ne charge jamais tout en RAM ─────
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        offset = 0
        total_rows = 0
        chunks_written = 0

        with tqdm(desc=desc, unit=" lignes", leave=True, dynamic_ncols=True, colour="cyan") as pbar:
            while True:
                chunk = query.slice(offset, chunk_size).collect(streaming=True)
                if len(chunk) == 0:
                    break

                if chunks_written == 0:
                    chunk.write_parquet(output_path)
                else:
                    existing = pl.read_parquet(output_path)
                    pl.concat([existing, chunk]).write_parquet(output_path)

                total_rows += len(chunk)
                chunks_written += 1
                offset += chunk_size
                pbar.update(len(chunk))
                pbar.set_postfix({"lignes": total_rows})

                if n is not None and total_rows >= n:
                    break

        print(f"  ✓ {total_rows} exemples sauvegardés → {output_path}")
        return total_rows
    else:
        # ── Mode en RAM (petits datasets / n limité) ─────────────────────
        with tqdm(desc=desc, unit=" batch", leave=True, dynamic_ncols=True, colour="cyan") as pbar:
            df = query.collect(streaming=True)
            pbar.update(1)
            pbar.set_postfix({"lignes": len(df)})

        print(f"  ✓ {len(df)} exemples chargés — colonnes : {df.columns}")
        return df


def save(df: pl.DataFrame, path: str = "data/examples.parquet") -> None:
    """Sauvegarde le DataFrame en format Parquet."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.write_parquet(path)
    print(f"Données sauvegardées dans '{path}'")


def load_all_splits(
    lang: str = "wol",
    task: str = "tts",
    n: int | None = None,
    output_dir: str = "data",
    chunk_size: int = 500,
) -> dict[str, int]:
    """
    Télécharge tous les splits disponibles pour une langue et une tâche.

    Utilise le mode streaming sur disque (par chunks) pour éviter les OOM
    sur les datasets volumineux (notamment TTS avec audio).

    Args:
        lang       : Code ISO de la langue.
        task       : 'asr' ou 'tts'.
        n          : Nombre d'exemples par split. Si None → tout le split.
        output_dir : Répertoire de sauvegarde local.
        chunk_size : Nombre de lignes par chunk.

    Returns:
        Dictionnaire {split_name: nombre_de_lignes}.
    """
    splits_map = ASR_SPLITS if task == "asr" else TTS_SPLITS
    results: dict[str, int] = {}
    lang_name = LANGUAGES[lang]['name']

    print(f"\n=== Téléchargement — {lang_name} ({task.upper()}) ===")
    for split in tqdm(list(splits_map.keys()), desc="Splits", unit="split",
                      colour="green", dynamic_ncols=True):
        try:
            suffix = f"_n{n}" if n is not None else ""
            path = f"{output_dir}/{lang}_{task}_{split}{suffix}.parquet"
            total = load_examples(
                lang=lang, task=task, split=split, n=n,
                chunk_size=chunk_size, output_path=path,
            )
            results[split] = total
        except Exception as e:
            tqdm.write(f"  [WARN] Split '{split}' ignoré : {e}")

    print(f"\n✓ {len(results)}/{len(splits_map)} splits téléchargés : {list(results.keys())}")
    return results


def load_local(path: str = "data/examples.parquet") -> pl.DataFrame:
    """Charge un fichier Parquet local en DataFrame Polars."""
    df = pl.read_parquet(path)
    print(f"{len(df)} exemples chargés depuis '{path}'")
    return df


# ─── Fonctions Audio ─────────────────────────────────────────────────────────

def decode_audio(row: dict) -> tuple:
    """
    Décode les bytes WAV d'une ligne du dataset en tableau numpy.

    Args:
        row: Dictionnaire d'une ligne (ex: df.row(0, named=True)).

    Returns:
        (data: np.ndarray, sample_rate: int)
    """
    import io
    import soundfile as sf

    audio = row["audio"]
    wav_bytes = audio["bytes"]
    data, sample_rate = sf.read(io.BytesIO(wav_bytes))
    print(f"Audio décodé — durée : {len(data)/sample_rate:.2f}s | sample rate : {sample_rate} Hz")
    return data, sample_rate


def save_audio(row: dict, output_path: str | None = None) -> str:
    """
    Sauvegarde l'audio d'une ligne en fichier WAV sur disque.

    Args:
        row:         Dictionnaire d'une ligne (ex: df.row(0, named=True)).
        output_path: Chemin de sortie. Par défaut : data/audio/<nom_original>.

    Returns:
        Chemin du fichier sauvegardé.
    """
    import os
    import soundfile as sf

    data, sample_rate = decode_audio(row)
    filename = row["audio"].get("path") or f"{row['id']}.wav"

    if output_path is None:
        os.makedirs("data/audio", exist_ok=True)
        output_path = f"data/audio/{filename}"

    sf.write(output_path, data, sample_rate)
    print(f"Audio sauvegardé : '{output_path}'")
    return output_path


def play_audio(row: dict) -> None:
    """
    Joue l'audio d'une ligne directement dans le terminal.

    Args:
        row: Dictionnaire d'une ligne (ex: df.row(0, named=True)).
    """
    import sounddevice as sd

    data, sample_rate = decode_audio(row)
    print(f"Lecture : {row.get('text', row.get('transcription', ''))}")
    sd.play(data, sample_rate)
    sd.wait()


if __name__ == "__main__":
    print("=== Langues disponibles ===")
    print(list_languages())
    print()
    # Téléchargement par chunks sur disque (évite les OOM sur gros datasets)
    total = load_examples(
        lang="wol", task="tts", split="train", n=None,
        chunk_size=500, output_path="data/wol_tts_train.parquet",
    )
    print(f"\n{total} exemples sauvegardés.")
    # play_audio(df.row(0, named=True))  # décommenter pour écouter
