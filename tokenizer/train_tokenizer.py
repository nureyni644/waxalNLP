"""
Script d'entraînement du tokenizer BPE SentencePiece — waxalNLP

Usage :
    uv run python tokenizer/train_tokenizer.py \\
        --input data/all_texts.txt \\
        --model_prefix tokenizer/waxal \\
        --vocab_size 16000

Sortie :
    tokenizer/waxal.model
    tokenizer/waxal.vocab
"""

import argparse
from pathlib import Path
import sentencepiece as spm


def train(
    input_file: str,
    model_prefix: str,
    vocab_size: int = 16_000,
    character_coverage: float = 0.9999,
    pad_id: int = 0,
    bos_id: int = 1,
    eos_id: int = 2,
    unk_id: int = 3,
) -> None:
    """
    Entraîne un tokenizer BPE SentencePiece.

    Args:
        input_file         : fichier texte (une phrase par ligne)
        model_prefix       : préfixe du fichier de sortie (.model, .vocab)
        vocab_size         : taille du vocabulaire (défaut : 16000)
        character_coverage : couverture des caractères (0.9999 pour les langues africaines)
    """
    spm.SentencePieceTrainer.Train(
        input=input_file,
        model_prefix=model_prefix,
        model_type="bpe",
        vocab_size=vocab_size,
        character_coverage=character_coverage,
        pad_id=pad_id,
        bos_id=bos_id,
        eos_id=eos_id,
        unk_id=unk_id,
        # Tokens spéciaux supplémentaires (si nécessaire)
        user_defined_symbols=[],
        # Options de normalisation adaptées aux langues africaines
        normalization_rule_name="nmt_nfkc",
        remove_extra_whitespaces=True,
        byte_fallback=True,  # permet d'encoder tout caractère inconnu
    )
    print(f"Tokenizer BPE entraîné → {model_prefix}.model ({vocab_size} tokens)")


def export_texts_from_parquet(parquet_dir: str, output_file: str) -> None:
    """
    Extrait les textes des fichiers Parquet WaxalNLP pour l'entraînement du tokenizer.

    Args:
        parquet_dir : répertoire contenant les fichiers .parquet
        output_file : fichier texte de sortie (une phrase par ligne)
    """
    import polars as pl

    parquet_files = sorted(Path(parquet_dir).glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Aucun fichier .parquet trouvé dans : {parquet_dir}")

    total = 0
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f_out:
        for f in parquet_files:
            df = pl.read_parquet(f)
            # Chercher la colonne texte (text ou transcription selon la tâche)
            for col in ("text", "transcription", "sentence"):
                if col not in df.columns:
                    continue

                for value in df[col].drop_nulls().to_list():
                    if isinstance(value, str):
                        text = value.strip()
                        if text:
                            f_out.write(text + "\n")
                            total += 1
                break

    print(f"{total} phrases exportées → {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner le tokenizer BPE SentencePiece")
    parser.add_argument("--input",        default="data/all_texts.txt", help="Fichier texte d'entrée")
    parser.add_argument("--model_prefix", default="tokenizer/waxal",   help="Préfixe du modèle de sortie")
    parser.add_argument("--vocab_size",   default=16_000, type=int,    help="Taille du vocabulaire")
    parser.add_argument("--parquet_dir",  default="data",  help="Répertoire de parquet à utiliser pour extraire les textes")
    args = parser.parse_args()

    if not Path(args.input).exists():
        export_texts_from_parquet(args.parquet_dir, args.input)

    train(
        input_file=args.input,
        model_prefix=args.model_prefix,
        vocab_size=args.vocab_size,
    )


if __name__ == "__main__":
    main()
