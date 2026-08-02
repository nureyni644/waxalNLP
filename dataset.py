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

    try:
        scan = pl.scan_parquet(path)
        query = scan.head(n) if n is not None else scan

        def _atomic_write_parquet(df: pl.DataFrame, dest_path: str) -> None:
            """Écrit un parquet de façon atomique pour éviter les fichiers tronqués."""
            tmp_path = f"{dest_path}.tmp"
            df.write_parquet(tmp_path)
            os.replace(tmp_path, dest_path)

        def _write_parquet_from_paths(paths: list[str], dest_path: str) -> None:
            """Matérialise un parquet à partir de plusieurs fichiers sans tout charger en RAM."""
            lazy_frame = pl.scan_parquet(paths)
            if hasattr(lazy_frame, "sink_parquet"):
                lazy_frame.sink_parquet(dest_path)
                return

            # Repli pour des versions Polars plus anciennes.
            final_df = lazy_frame.collect(engine="streaming")
            _atomic_write_parquet(final_df, dest_path)

        desc = f"{LANGUAGES[lang]['name']} | {task.upper()} | {split} ({label})"
        print(f"  ⏳ Téléchargement en cours… (connexion HuggingFace, patientez)")

        if output_path is not None:
            # ── Mode streaming sur disque avec reprise robuste par chunks ─────
            # Chaque chunk est sauvegardé dans un fichier séparé .parts.
            # En cas de crash, les chunks déjà écrits restent exploitables.
            import re

            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            parts_dir = f"{output_path}.parts"
            os.makedirs(parts_dir, exist_ok=True)

            part_re = re.compile(r"^part_(\d{12})_(\d{12})\.parquet$")

            def _write_chunk_part(start: int, chunk_df: pl.DataFrame) -> tuple[str, int]:
                rows = len(chunk_df)
                end = start + rows
                part_name = f"part_{start:012d}_{end:012d}.parquet"
                part_path = os.path.join(parts_dir, part_name)
                _atomic_write_parquet(chunk_df, part_path)
                return part_path, rows

            def _list_valid_parts() -> list[tuple[int, int, str]]:
                parts: list[tuple[int, int, str]] = []
                for name in os.listdir(parts_dir):
                    match = part_re.match(name)
                    if not match:
                        continue
                    start = int(match.group(1))
                    end = int(match.group(2))
                    if end <= start:
                        continue
                    parts.append((start, end, os.path.join(parts_dir, name)))
                parts.sort(key=lambda x: x[0])
                return parts

            def _contiguous_prefix(parts: list[tuple[int, int, str]]) -> tuple[int, list[str]]:
                expected_start = 0
                valid_paths: list[str] = []
                for start, end, pth in parts:
                    if start != expected_start:
                        break
                    valid_paths.append(pth)
                    expected_start = end
                return expected_start, valid_paths

            # Compatibilité: si un ancien fichier final existe et pas de .parts,
            # on l'utilise comme base en l'important comme premier chunk.
            existing_parts = _list_valid_parts()
            if not existing_parts and os.path.exists(output_path):
                try:
                    existing_df = pl.read_parquet(output_path)
                    imported_path, imported_rows = _write_chunk_part(0, existing_df)
                    print(
                        "  ↻ Migration automatique de l'ancien fichier final "
                        f"vers chunks de reprise ({imported_rows} lignes)."
                    )
                    existing_parts = [(0, imported_rows, imported_path)]
                except Exception as read_exc:
                    msg = str(read_exc)
                    if "PAR1" in msg or "File out of specification" in msg:
                        from datetime import datetime

                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        backup_path = f"{output_path}.corrupt_{stamp}"
                        os.replace(output_path, backup_path)
                        print(
                            "  [WARN] Fichier parquet partiel/corrompu détecté. "
                            f"Sauvegardé sous : {backup_path}"
                        )
                        print(
                            "  ↻ Reprise impossible sur ce fichier final, "
                            "mais les chunks valides seront conservés s'ils existent."
                        )
                    else:
                        raise RuntimeError(
                            f"Impossible de lire le fichier existant '{output_path}' pour reprise. "
                            f"Détail : {read_exc}"
                        ) from read_exc

            existing_parts = _list_valid_parts()
            downloaded_rows, contiguous_paths = _contiguous_prefix(existing_parts)

            if len(contiguous_paths) < len(existing_parts):
                ignored = len(existing_parts) - len(contiguous_paths)
                print(
                    f"  [WARN] {ignored} chunk(s) non contigu(s) ignoré(s) dans {parts_dir}"
                )

            if downloaded_rows > 0:
                print(
                    f"  ↻ Reprise du téléchargement : {downloaded_rows} lignes déjà présentes dans {parts_dir}"
                )

            if n is not None and downloaded_rows >= n:
                _write_parquet_from_paths(contiguous_paths, output_path)
                print(f"  ✓ Fichier déjà complet ({downloaded_rows} lignes) → {output_path}")
                return int(downloaded_rows)

            offset = int(downloaded_rows)
            total_rows = int(downloaded_rows)

            with tqdm(
                desc=desc,
                total=n,
                initial=(total_rows if n is not None else 0),
                unit=" lignes",
                leave=True,
                dynamic_ncols=True,
                colour="cyan",
                mininterval=0.1,
            ) as pbar:
                while True:
                    chunk = query.slice(offset, chunk_size).collect(engine="streaming")
                    rows = len(chunk)
                    if rows == 0:
                        break

                    _, written_rows = _write_chunk_part(offset, chunk)
                    offset += written_rows
                    total_rows += written_rows
                    pbar.update(written_rows)
                    pbar.set_postfix({"lignes": total_rows})

                    if n is not None and total_rows >= n:
                        break

            # Construire/mettre à jour le fichier final depuis les chunks contigus.
            final_parts = _list_valid_parts()
            final_rows, final_paths = _contiguous_prefix(final_parts)
            if final_rows == 0 or not final_paths:
                raise RuntimeError(
                    f"Aucun chunk valide trouvé dans '{parts_dir}' après téléchargement."
                )

            _write_parquet_from_paths(final_paths, output_path)

            print(f"  ✓ {final_rows} exemples sauvegardés → {output_path}")
            return int(final_rows)
        else:
            # ── Mode en RAM (petits datasets / n limité) ─────────────────────
            with tqdm(total=1, desc=desc, unit=" batch", leave=True, dynamic_ncols=True, colour="cyan") as pbar:
                df = query.collect(engine="streaming")
                pbar.update(1)
                pbar.set_postfix({"lignes": len(df)})

            print(f"  ✓ {len(df)} exemples chargés — colonnes : {df.columns}")
            return df
    except Exception as exc:
        raise RuntimeError(
            f"Impossible de télécharger '{split}' pour la langue '{lang}' et la tâche '{task}' depuis '{path}'. "
            f"Détail : {exc}"
        ) from exc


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
    import os
    from datetime import datetime

    part_dir = f"{path}.parts"

    # Tentative de lecture du fichier final. En cas d'erreur, tenter la reprise
    # depuis le répertoire de chunks `.parts` si présent.
    try:
        df = pl.read_parquet(path)
        print(f"{len(df)} exemples chargés depuis '{path}'")
        return df
    except Exception as exc:
        msg = str(exc)
        # Si un dossier de parts existe, reconstruire à partir des chunks.
        if os.path.isdir(part_dir):
            part_paths = sorted(
                os.path.join(part_dir, name)
                for name in os.listdir(part_dir)
                if name.endswith(".parquet")
            )
            if not part_paths:
                raise FileNotFoundError(f"Aucun chunk parquet trouvé dans '{part_dir}'")

            print(f"  [WARN] Erreur en lisant '{path}': {msg}")
            print(f"  ↻ Reconstruction depuis les chunks dans '{part_dir}'…")

            df = pl.scan_parquet(part_paths).collect(engine="streaming")

            # Tenter de restaurer un fichier final valide pour faciliter les runs futurs.
            try:
                tmp_path = f"{path}.tmp"
                df.write_parquet(tmp_path)
                os.replace(tmp_path, path)
                print(f"  ✓ Fichier final reconstruit et écrit → '{path}'")
            except Exception as write_exc:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                backup = f"{path}.rebuild_failed_{stamp}"
                try:
                    os.replace(path, backup)
                    print(f"  [WARN] Sauvegarde du fichier corrompu vers : {backup}")
                except Exception:
                    pass
                print(f"  [WARN] Impossible d'écrire le fichier final reconstruit : {write_exc}")

            print(f"{len(df)} exemples chargés depuis '{part_dir}'")
            return df
        # Aucun dossier de parts — remonter l'erreur originale.
        raise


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
