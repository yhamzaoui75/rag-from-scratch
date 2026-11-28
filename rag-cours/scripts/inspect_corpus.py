"""Diagnostic du corpus : vérifie ce que le loader extrait de chaque PDF.

Pour chaque PDF de data/raw (sous-dossiers compris), affiche le cours, le
nombre de pages brutes et conservées, le nombre de mots, la moyenne de mots
par page et les lignes retirées comme en-têtes/pieds de page. Sert à repérer
un fichier problématique (scan sans texte, en-tête mal détecté, pages
presque toutes écartées) avant d'indexer. Ce n'est pas du code du pipeline :
il n'a pas de test.

Usage : uv run python scripts/inspect_corpus.py [dossier]   (défaut : data/raw)
"""

import sys
from pathlib import Path

from ragcours.loader import extract_raw_pages, find_repeated_lines, load_pdf

raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")

# rglob : parcourt aussi les sous-dossiers (un sous-dossier = un cours).
pdf_files = sorted(raw_dir.rglob("*.pdf"))
if not pdf_files:
    sys.exit(f"Aucun PDF trouvé dans {raw_dir}")

total_raw = total_kept = total_words = 0
for pdf in pdf_files:
    # Même règle que load_directory : le cours est le nom du sous-dossier.
    course = pdf.stem if pdf.parent == raw_dir else pdf.parent.name
    raw_pages = extract_raw_pages(pdf)
    pages = load_pdf(pdf, course=course)
    words = sum(len(page.text.split()) for page in pages)
    words_per_page = words / len(pages) if pages else 0

    total_raw += len(raw_pages)
    total_kept += len(pages)
    total_words += words

    print(
        f"{course[:24]:24} {pdf.name[:32]:32} "
        f"{len(raw_pages):4} p. -> {len(pages):4} gardées | "
        f"{words:6} mots ({words_per_page:4.0f}/p.) | "
        f"retirées : {sorted(find_repeated_lines(raw_pages))}"
    )

print(f"\nTOTAL : {len(pdf_files)} PDF, {total_raw} pages -> {total_kept} gardées, {total_words} mots")