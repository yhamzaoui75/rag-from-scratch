"""Découpage des pages de cours en chunks pour la recherche.

Un chunk est l'unité que l'on encode en un vecteur et que l'on
renvoie au LLM (brique 7). Ce module transforme la liste de 'Page'
produite par le loader en une liste de 'Chunk', avec deux stratégies :

- "fixed"     : fenêtre glissante de mots, taille mesurée en tokens. C'est la
                baseline : simple, prévisible, mais elle coupe au milieu des
                phrases et des paragraphes.
- "recursive" : on découpe d'abord aux paragraphes, puis aux lignes, puis aux
                phrases, puis aux mots, seulement si un morceau est trop long.
                Les chunks respectent la structure du texte.

Les deux stratégies partagent le même mécanisme : on produit d'abord des
« atomes » (des mots, ou des morceaux de texte), puis on les regroupe en
chunks d'au plus 'chunk_size' tokens avec un recouvrement d'au plus 'overlap'
tokens (_merge_atoms). Seule la façon de produire les atomes change.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ragcours.loader import Page

TokenCounter = Callable[[str], int]

# Séparateurs du découpage récursif, du plus grossier au plus fin :
# paragraphe, ligne, fin de phrase, mot.
DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")

# Texte inséré entre la dernière portion d'une page et la première de la
# suivante, quand un chunk déborde sur deux pages.
PAGE_BREAK = "\n\n"

STRATEGIES = ("fixed", "recursive")


# --------------------------------------------------------------------------
# Structures de données
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Chunk:
    """Un morceau de cours prêt à être encodé, avec ce qu'il faut pour le citer.

    'chunk_id' est un identifiant lisible et déterministe ("biau.pdf::0007"),
    'text' le contenu, 'source' et 'course' viennent des pages d'origine,
    'page_start' et 'page_end' donnent l'intervalle de pages couvert (égales
    si le chunk tient sur une page), 'n_tokens' la longueur mesurée avec le
    tokenizer utilisé pour le découpage. Un chunk peut déborder sur la page
    suivante, ce qui évite de couper une explication en bas de page ; c'est
    pour cela qu'on garde un intervalle et non un seul numéro de page.

    Notes:
        - Figé ('frozen=True') comme 'Page' : rien en aval ne doit le modifier.
        - L'identifiant dépend des paramètres de découpage : changer
          'chunk_size' renumérote tout. C'est pourquoi le jeu d'évaluation
          référence des (fichier, page) et non des chunk_id.
    """

    chunk_id: str
    text: str
    source: str
    course: str
    page_start: int
    page_end: int
    n_tokens: int


@dataclass(frozen=True)
class _Atom:
    """Plus petite unité manipulée par le regroupement : un mot ou un morceau de texte.

    'text' inclut le séparateur qui le suit (espace, "\\n", ". " ou saut de
    page), ce qui permet de reconstruire le texte d'un chunk par simple
    concaténation, sans deviner quel séparateur remettre. 'page' est la page
    d'origine de l'atome et 'n_tokens' sa longueur en tokens, calculée une
    seule fois. Classe interne : elle ne sort jamais de ce module.

    Notes:
        - Compter les tokens atome par atome puis additionner est exact pour
          un tokenizer WordPiece (BERT, BGE), qui découpe d'abord sur les
          espaces et la ponctuation ; c'est une bonne approximation pour un
          tokenizer BPE (OpenAI). Le compte final du chunk est recalculé
          sur son texte complet.
    """

    text: str
    page: int
    n_tokens: int


# --------------------------------------------------------------------------
# Compteur de tokens réel
# --------------------------------------------------------------------------
def make_hf_token_counter(model_name: str) -> TokenCounter:
    """Construit un compteur de tokens basé sur le tokenizer d'un modèle Hugging Face.

    Indispensable pour mesurer les chunks avec exactement la même règle que le 
    modèle d'embedding, afin d'éviter qu'il ne tronque silencieusement la fin 
    du texte (ex: la limite de 512 tokens). Utilise la bibliothèque 'tokenizers'.
    """
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_pretrained(model_name)

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    
    return count_tokens


# --------------------------------------------------------------------------
# Découpage récursif d'un texte
# --------------------------------------------------------------------------
def split_recursive(
    text: str,
    max_tokens: int,
    count_tokens: TokenCounter,
    separators: Sequence[str] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Découpe un texte en morceaux d'au plus 'max_tokens' en respectant sa structure.

    Coupe d'abord aux gros séparateurs (ex: sauts de paragraphe) et ne redécoupe 
    récursivement avec des séparateurs plus fins (phrases, mots) que si le morceau 
    est encore trop long. Les séparateurs sont conservés pour garantir que la 
    concaténation des morceaux redonne exactement le texte d'origine.
    """
    if count_tokens(text) <= max_tokens or not separators:
        return [text]

    separator, finer_separators = separators[0], separators[1:]
    parts = text.split(separator)
    if len(parts) == 1:
        return split_recursive(text, max_tokens, count_tokens, finer_separators)

    pieces: list[str] = []
    for index, part in enumerate(parts):
        is_last = index == len(parts) - 1
        if not is_last:
            part = part + separator
        if not part:
            continue
        if count_tokens(part) <= max_tokens:
            pieces.append(part)
        else:
            pieces.extend(
                split_recursive(part, max_tokens, count_tokens, finer_separators)
            )
    return pieces


# --------------------------------------------------------------------------
# Construction des atomes pour un document
# --------------------------------------------------------------------------
def _word_atoms(pages: Sequence[Page], count_tokens: TokenCounter) -> list[_Atom]:
    """Transforme les pages en une suite de mots (stratégie "fixed").

    Chaque mot devient un atome suivi d'un espace, sauf le dernier mot d'une 
    page qui est suivi d'un saut de page. Les retours à la ligne internes sont 
    ignorés pour garder cette baseline volontairement simple.
    """
    atoms: list[_Atom] = []
    for page in pages:
        words = page.text.split()
        for index, word in enumerate(words):
            is_last_word = index == len(words) - 1
            separator = PAGE_BREAK if is_last_word else " "
            atoms.append(_Atom(word + separator, page.page, count_tokens(word)))
    return atoms  


def _recursive_atoms(
    pages: Sequence[Page], chunk_size: int, count_tokens: TokenCounter
) -> list[_Atom]:
    """Transforme les pages d'un document en morceaux structurés (stratégie "recursive").

    Elle prend les pages d'un même document et la taille cible des chunks, et
    renvoie, page par page, les morceaux de split_recursive (paragraphes
    entiers quand ils tiennent, sinon lignes, phrases ou mots). On découpe
    page par page pour qu'un atome n'appartienne qu'à une seule page, ce qui
    rend 'page_start' et 'page_end' exacts ; c'est le regroupement qui
    permet ensuite à un chunk de déborder sur la page suivante.

    Notes:
        - Le saut de page est ajouté au dernier morceau de chaque page, pour
          que deux pages ne soient jamais collées au milieu d'un mot.
    """
    atoms: list[_Atom] = []
    for page in pages:
        pieces = split_recursive(page.text, chunk_size, count_tokens)
        for index, piece in enumerate(pieces):
            is_last_piece = index == len(pieces) - 1
            if is_last_piece:
                piece = piece + PAGE_BREAK
            atoms.append(_Atom(piece, page.page, count_tokens(piece)))
    return atoms


# --------------------------------------------------------------------------
# Regroupement des atomes en chunks
# --------------------------------------------------------------------------
def _merge_atoms(
    atoms: Sequence[_Atom], chunk_size: int, overlap: int
) -> list[list[_Atom]]:
    """Regroupe des atomes consécutifs en chunks d'au plus 'chunk_size' tokens avec recouvrement.

    Remplit chaque chunk de façon gloutonne, puis repart en arrière sur les atomes 
    précédents (jusqu'à 'overlap' tokens) pour que les phrases à la frontière ne 
    soient pas coupées. Le recouvrement réel est "au plus 'overlap'" car il s'aligne 
    sur les atomes. Si un atome seul dépasse la limite, il forme un chunk isolé 
    pour ne pas perdre de texte.
    """
    groups: list[list[_Atom]] = []
    start = 0
    while start < len(atoms):
        end = start
        total_tokens = 0
        while end < len(atoms):
            fits = total_tokens + atoms[end].n_tokens <= chunk_size
            if end > start and not fits:
                break
            total_tokens += atoms[end].n_tokens
            end += 1
        groups.append(list(atoms[start:end]))

        if end >= len(atoms):
            break

        new_start = end
        overlap_tokens = 0
        while new_start - 1 > start:
            previous = atoms[new_start - 1]
            if overlap_tokens + previous.n_tokens > overlap:
                break
            overlap_tokens += previous.n_tokens
            new_start -= 1
        start = new_start
    return groups


# --------------------------------------------------------------------------
# Point d'entrée
# --------------------------------------------------------------------------
def _group_by_source(pages: Sequence[Page]) -> dict[str, list[Page]]:
    """Regroupe les pages par fichier source, en conservant leur ordre d'arrivée.

    Renvoie un dictionnaire {source: pages}. On isole chaque document pour 
    qu'un chunk ne mélange jamais la fin d'un cours et le début d'un autre.
    """
    by_source: dict[str, list[Page]] = {}
    for page in pages:
        by_source.setdefault(page.source, []).append(page)
    return by_source


def chunk_pages(
    pages: Sequence[Page],
    chunk_size: int,
    overlap: int,
    count_tokens: TokenCounter,
    strategy: str = "recursive",
) -> list[Chunk]:
    """Découpe les pages de cours en chunks d'au plus 'chunk_size' tokens avec recouvrement.

    Traite chaque document indépendamment (pour ne pas mélanger les cours) et 
    applique la stratégie choisie ("recursive" ou "fixed"). Valide les paramètres 
    en entrée. Le compteur de tokens est injecté pour s'adapter facilement 
    aux tests et à la production.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap must be in [0, chunk_size), got {overlap}")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")

    chunks: list[Chunk] = []
    for source, document_pages in _group_by_source(pages).items():
        if strategy == "fixed":
            atoms = _word_atoms(document_pages, count_tokens)
        else:
            atoms = _recursive_atoms(document_pages, chunk_size, count_tokens)

        chunk_number = 0
        for group in _merge_atoms(atoms, chunk_size, overlap):
            text = "".join(atom.text for atom in group).strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::{chunk_number:04d}",
                    text=text,
                    source=source,
                    course=document_pages[0].course,
                    page_start=group[0].page,
                    page_end=group[-1].page,
                    n_tokens=count_tokens(text),
                )
            )
            chunk_number += 1
    return chunks