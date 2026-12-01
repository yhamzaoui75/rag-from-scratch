"""Chargement et nettoyage des PDF de cours.

Ce module transforme un dossier de PDF en une liste de 'Page' propres,
prêtes à être découpées en chunks. La page est l'unité de base parce que
c'est elle que le RAG citera dans ses réponses ("Biau, p.5").

Pipeline pour un fichier :
    PDF -> texte brut par page (extract_raw_pages)
        -> détection des en-têtes/pieds répétés (find_repeated_lines)
        -> supression de ces lignes (remove_lines)
        -> nettoyage typographique (clean_text)
        -> filtrage des pages quasi vides (load_pdf)

"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

# Une suite de chiffres : sert à rendre identiques "Statistical Learning 5"
# et "Statistical Learning 6".
_DIGITS = re.compile(r"\d+")

# Une lettre ou un chiffre, un tiret, un retour à la ligne, puis une lettre ou
# un chiffre : c'est une césure de fin de ligne ("esti-\nmator").
_HYPHENATION = re.compile(r"(\w)-\n(\w)")

# Puces des slides, suivies d'éventuels espaces : puces Unicode classiques
# (Beamer, HTML) et caractères de la « zone d'usage privé » Unicode
# (U+E000 à U+F8FF), où PowerPoint range ses puces Wingdings (ex. U+F07D).
_BULLETS = re.compile(r"[▶•⋄►▪\ue000-\uf8ff]\s*")

# Espaces et tabulations répétés (mais pas les retours à la ligne).
_HORIZONTAL_SPACES = re.compile(r"[ \t]+")

# Trois retours à la ligne ou plus : on les réduit à une seule ligne vide.
_MANY_NEWLINES = re.compile(r"\n{3,}")

# Points de conduite d'une table des matières : au moins 4 points,
# espacés ou non (". . . ." ou "...."). Trois points ("x1, ..., xn")
# ne suffisent pas, pour ne pas confondre avec une ellipse mathématique.
_DOT_LEADER = re.compile(r"(?:\.\s?){4,}")


@dataclass(frozen=True)
class Page:
    text: str
    source: str    # nom du fichier, ex. "coursgerardbiau.pdf"
    page: int      # numéro d'origine, commence à 1
    course: str    # nom du fichier sans extension


def extract_raw_pages(path: Path) -> list[str]:
    """Extrait le texte brut de chaque page.
    
    Retourne une liste de str, indexée par page (pages numérotées à partir de 1 :
    l'élément d'indice i-1 correspond à la page i).
    """
    texts: list[str] = []
    with pymupdf.open(path) as document:
        for page in document:
            texts.append(page.get_text())
    return texts

def normalize_line(line: str) -> str:
    """Remplace les nombres par '#' et supprime les espaces aux extrémités.
    
    Permet de détecter les en-têtes et pieds de page répétés dont seuls les
    numéros changent (ex. "6 / 76" devient "# / #").
    """
    return _DIGITS.sub("#", line.strip())


def _edge_indices(number_of_lines:int, edge: int) -> set[int]:
    """Renvoie les indices des `edge` premières et dernières lignes d'une page.

    Sert à définir de façon cohérente la "zone de bord" pour la détection et 
    la suppression des en-têtes/pieds de page.
    """
    first_lines = set(range(min(edge, number_of_lines)))
    last_lines = set(range(max(number_of_lines - edge, 0), number_of_lines))
    return first_lines | last_lines


def _non_empty_lines(text: str) -> list[str]:
    """Découpe un texte en lignes et retire celles qui sont vides.

    Indispensable avant de calculer les bords pour que les lignes vides 
    ne décalent pas les indices des vrais en-têtes et pieds de page.
    """
    return [line for line in text.splitlines() if line.strip()]


def find_repeated_lines(pages: list[str], min_ratio: float = 0.5, edge: int = 5) -> set[str]:
    """Détecte les en-têtes et pieds de page répétés sur au moins 'min_ratio' des pages.

    Seules les lignes de bord (`edge` premières et dernières) sont inspectées, 
    pour éviter de supprimer du contenu récurrent au milieu des pages (ex: formules). 
    Renvoie un ensemble vide si le document a moins de 3 pages.
    
    Astuce : un 'set' par page garantit qu'une ligne n'est comptée qu'une seule fois.
    """
    if len(pages) < 3:
        return set()

    pages_containing: Counter[str] = Counter()
    for text in pages:
        lines = _non_empty_lines(text)
        edge_positions = _edge_indices(len(lines), edge)
        candidates = {normalize_line(lines[i]) for i in edge_positions}
        pages_containing.update(candidates)

    threshold = min_ratio * len(pages)
    return {line for line, count in pages_containing.items() if count >= threshold}


def remove_lines(text: str, lines: set[str], edge: int = 5) -> str:
    """Retire d'une page les en-têtes et pieds de page détectés.
    
    Une ligne n'est retirée que si elle se trouve en bord de page (même logique 
    que la détection) pour éviter de supprimer par erreur une ligne identique 
    située au milieu du contenu. Les lignes vides sont également écartées.
    """
    kept_lines = _non_empty_lines(text)
    edge_positions = _edge_indices(len(kept_lines), edge)

    result: list[str] = []
    for position, line in enumerate(kept_lines):
        is_on_edge = position in edge_positions
        is_repeated = normalize_line(line) in lines
        if is_on_edge and is_repeated:
            continue
        result.append(line)
    return "\n".join(result)


def clean_text(text: str) -> str:
    """Nettoie le texte d'une page pour le rendre compatible avec la recherche.
    
    Applique la normalisation NFKC (ligatures), recolle les mots coupés 
    (césures), remplace les puces par "- ", et réduit les espaces multiples 
    ainsi que les sauts de ligne consécutifs. L'ordre de ces étapes permet 
    d'éviter que des mots comme "deﬁnition" ou "esti-\\nmator" ne ratent 
    la correspondance lors d'une requête utilisateur.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _HYPHENATION.sub(r"\1\2", text)
    text = _BULLETS.sub("- ", text)
    text = _HORIZONTAL_SPACES.sub(" ", text)

    stripped_lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(stripped_lines)

    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def is_table_of_contents(text: str, min_ratio: float = 0.2) -> bool:
    """Indique si une page est une table des matières (via ses points de conduite).

    Renvoie True si au moins `min_ratio` (20 % par défaut) des lignes non vides 
    contiennent des points de conduite (". . . . 104"). Ces pages ne répondent à 
    aucune question mais rassemblent tous les titres du cours : leurs chunks 
    agissent comme des "aimants" dans le top-k et évitent d'être indexés. 
    Une page vide renvoie False.
    """
    lines = _non_empty_lines(text)
    if not lines:
        return False
    leader_lines = sum(1 for line in lines if _DOT_LEADER.search(line))
    return leader_lines / len(lines) >= min_ratio


def load_pdf(path: Path, min_words: int = 5, course: str | None = None) -> list[Page]:
    """Charge un PDF et renvoie ses pages nettoyées, sans les pages quasi vides.
    
    Les en-têtes sont détectés sur l'ensemble du document avant d'être retirés 
    page par page. Les pages de moins de 'min_words' mots (ex: slides avec 
    seulement une figure) sont écartées, mais les numéros de page d'origine 
    (commençant à 1) sont strictement conservés pour garantir des citations exactes.
    """
    path = Path(path)
    raw_pages = extract_raw_pages(path)
    repeated_lines = find_repeated_lines(raw_pages)
    course_name = course or path.stem

    pages: list[Page] = []
    for page_number, raw_text in enumerate(raw_pages, start=1):
        without_headers = remove_lines(raw_text, repeated_lines)
        cleaned = clean_text(without_headers)
        if len(cleaned.split()) < min_words:
            continue
        if is_table_of_contents(cleaned):
            continue
        pages.append(
            Page(text=cleaned, source=path.name, page=page_number, course=course_name)
        )
    return pages


def load_directory(directory: Path, min_words: int = 5) -> list[Page]:
    """Charge tous les PDF d'un dossier (triés par nom) et renvoie leurs pages.
    
    Lève 'FileNotFoundError' si le dossier n'existe pas et 'ValueError' s'il 
    ne contient aucun PDF. Le tri alphabétique garantit un résultat 
    reproductible d'une machine à l'autre.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")

    pdf_files = sorted(directory.rglob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF found in {directory}")

    all_pages: list[Page] = []
    for pdf_file in pdf_files:
        if pdf_file.parent == directory:
            course = pdf_file.stem
        else:
            course = pdf_file.parent.name
        all_pages.extend(load_pdf(pdf_file, min_words=min_words, course=course))
    return all_pages
