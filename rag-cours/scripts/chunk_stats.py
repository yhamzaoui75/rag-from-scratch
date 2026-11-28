"""Statistiques de découpage du corpus, pour choisir chunk_size en connaissance de cause.

Pour chaque stratégie ("fixed", "recursive") et chaque taille testée, affiche
le nombre de chunks, la longueur médiane et maximale en tokens, la part de
chunks à cheval sur deux pages et la part de « fragments » (chunks de moins
d'un quart de la taille cible, souvent des fins de document ou des slides
très courtes). Les longueurs sont mesurées avec le tokenizer du modèle
d'embedding, celui qui tronque. Outil de diagnostic, sans test.

Usage :
    uv run python scripts/chunk_stats.py            # tokenizer réel (Internet au 1er lancement)
    uv run python scripts/chunk_stats.py --words    # approximation 1 mot = 1 token, hors ligne
"""

import statistics
import sys

from ragcours.chunking import STRATEGIES, chunk_pages, make_hf_token_counter
from ragcours.config import get_settings
from ragcours.loader import load_directory

SIZES = (128, 256, 384)  # bge-small-en-v1.5 : 512 tokens max, dont 2 spéciaux
OVERLAP_RATIO = 0.125    # recouvrement = 1/8 de la taille

settings = get_settings()
if "--words" in sys.argv:
    def count_tokens(text: str) -> int:
        return len(text.split())
    print("Compteur : 1 mot = 1 token (approximation)\n")
else:
    count_tokens = make_hf_token_counter(settings.embedding_model)
    print(f"Compteur : tokenizer de {settings.embedding_model}\n")

pages = load_directory(settings.data_dir)
print(f"{len(pages)} pages chargées depuis {settings.data_dir}\n")
print(f"{'stratégie':10} {'taille':>6} {'overlap':>7} {'chunks':>7} {'médiane':>8} {'max':>5} {'2 pages':>8} {'fragments':>10}")

for strategy in STRATEGIES:
    for size in SIZES:
        overlap = int(size * OVERLAP_RATIO)
        chunks = chunk_pages(pages, size, overlap, count_tokens, strategy=strategy)
        lengths = [c.n_tokens for c in chunks]
        spanning = sum(c.page_start != c.page_end for c in chunks) / len(chunks)
        fragments = sum(n < size / 4 for n in lengths) / len(chunks)
        print(
            f"{strategy:10} {size:6} {overlap:7} {len(chunks):7} "
            f"{statistics.median(lengths):8.0f} {max(lengths):5} "
            f"{spanning:8.0%} {fragments:10.0%}"
        )