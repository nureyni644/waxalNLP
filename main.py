"""
Point d'entrée principal — waxalNLP

Usage:
    # Télécharger tous les splits (train + validation + test)
    uv run main.py download --lang wol --task tts

    # Télécharger un seul split avec limite d'exemples
    uv run main.py download --lang wol --task tts --split train --n 200

    # Charger un fichier local
    uv run main.py load --path data/wol_tts_train.parquet
"""

import argparse
import sys

from dataset import load_examples, load_all_splits, load_local, list_languages


def cmd_download(args: argparse.Namespace) -> None:
    """Télécharge le dataset depuis HuggingFace et le sauvegarde localement."""
    if args.split is None:
        # Aucun split précisé → télécharger tous les splits disponibles
        load_all_splits(
            lang=args.lang,
            task=args.task,
            n=args.n,
            output_dir="data",
            chunk_size=args.chunk_size,
        )
    else:
        # Un seul split — streaming sur disque par chunks
        suffix = f"_n{args.n}" if args.n is not None else ""
        output = args.output or f"data/{args.lang}_{args.task}_{args.split}{suffix}.parquet"
        load_examples(
            lang=args.lang,
            task=args.task,
            split=args.split,
            n=args.n,
            chunk_size=args.chunk_size,
            output_path=output,
        )


def cmd_load(args: argparse.Namespace) -> None:
    """Charge le dataset depuis un fichier local."""
    df = load_local(args.path)
    print(df.head(5))


def cmd_list(_args: argparse.Namespace) -> None:
    """Liste toutes les langues disponibles."""
    print(list_languages())


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="waxalNLP",
        description="Outil de gestion du dataset google/WaxalNLP",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── Sous-commande : download ──────────────────────────────────────────────
    dl = subparsers.add_parser("download", help="Télécharger le dataset depuis HuggingFace")
    dl.add_argument("--lang",   default="wol",   help="Code de la langue  (défaut: wol)")
    dl.add_argument("--task",   default="tts",   choices=["asr", "tts"], help="Tâche (défaut: tts)")
    dl.add_argument("--split",  default=None, choices=["train", "validation", "test", "unlabeled"],
                    help="Split à télécharger. Si absent → tous les splits (train, validation, test)")
    dl.add_argument("--n",      default=None, type=int, help="Nombre d'exemples (défaut: tout le dataset)")
    dl.add_argument("--output", default=None, help="Chemin de sauvegarde (défaut: data/<lang>_<task>_<split>.parquet)")
    dl.add_argument("--chunk-size", default=500, type=int, dest="chunk_size",
                    help="Nombre de lignes par chunk pour le téléchargement (défaut: 500). "
                         "Réduire si problème de mémoire.")

    # ── Sous-commande : load ──────────────────────────────────────────────────
    ld = subparsers.add_parser("load", help="Charger le dataset depuis un fichier local")
    ld.add_argument("--path", default="data/examples.parquet",
                    help="Chemin du fichier parquet local (défaut: data/examples.parquet)")

    # ── Sous-commande : list ──────────────────────────────────────────────────
    subparsers.add_parser("list", help="Lister toutes les langues disponibles")

    args = parser.parse_args()

    try:
        if args.command == "download":
            cmd_download(args)
        elif args.command == "load":
            cmd_load(args)
        elif args.command == "list":
            cmd_list(args)
    except Exception as exc:  # pragma: no cover - simple CLI safety net
        print(f"Erreur : {exc}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    data_train = "data/wol_tts_train.parquet"
    import polars as pl
    data = pl.read_parquet(data_train)
    print(f"Loaded {len(data)} rows from {data_train}")
    print(data.head(5))
    # main()