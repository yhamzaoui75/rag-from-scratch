"""Tests de chargement et de nettoyage des PDF.

Deux familles de tests :
- tests unitaires sur des chaînes (clean_text, find_repeated_lines...) :
  rapides, sans fichier, ils vérifient chaque règle de nettoyage isolément ;
- tests d'intégration sur de vrais PDF, générés à la volée dans un dossier
  temporaire (tmp_path) : aucun fichier binaire à versionner.
"""

import dataclasses
from pathlib import Path

import pymupdf
import pytest

from ragcours.loader import (
    Page,
    clean_text,
    find_repeated_lines,
    is_table_of_contents,
    load_directory,
    load_pdf,
    normalize_line,
    remove_lines,
)


# --------------------------------------------------------------------------
# Fixture : fabrique de PDF de test
# --------------------------------------------------------------------------
@pytest.fixture
def make_pdf(tmp_path):
    """Renvoie une fonction qui crée un PDF dont chaque élément de
    `pages` est le texte d'une page (lignes séparées par \\n)."""

    def _make(name: str, pages: list[str]) -> Path:
        doc = pymupdf.open()
        for text in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text, fontsize=11)
        path = tmp_path / name
        doc.save(path)
        doc.close()
        return path

    return _make


# --------------------------------------------------------------------------
# clean_text
# --------------------------------------------------------------------------
def test_clean_text_expands_ligatures():
    # "ﬁ" (U+FB01) est un seul caractère : sans normalisation,
    # "deﬁnition" ne correspondrait jamais à la requête "definition".
    assert clean_text("deﬁnition") == "definition"


def test_clean_text_joins_hyphenated_words():
    assert clean_text("the esti-\nmator is biased") == "the estimator is biased"


def test_clean_text_replaces_slide_bullets():
    assert clean_text("▶It improves performance") == "- It improves performance"


def test_clean_text_replaces_powerpoint_private_use_bullets():
    # PowerPoint exporte ses puces Wingdings dans la zone d'usage privé
    # Unicode (ici U+F07D), collées au premier mot.
    assert clean_text("\uf07dDeep Learning is popular") == "- Deep Learning is popular"


def test_clean_text_collapses_spaces_and_blank_lines():
    assert clean_text("a   b\t\tc\n\n\n\n\nd") == "a b c\n\nd"


def test_clean_text_strips_lines_and_ends():
    assert clean_text("   hello  \n   world   ") == "hello\nworld"


# --------------------------------------------------------------------------
# Détection des en-têtes / pieds de page répétés
# --------------------------------------------------------------------------
def test_normalize_line_replaces_numbers():
    assert normalize_line("  5 / 76 ") == "# / #"
    assert normalize_line("Statistical Learning 12") == "Statistical Learning #"


def test_repeated_header_with_page_numbers_is_detected():
    pages = [f"My Course\ncontent {i}\n{i} / 4" for i in range(1, 5)]
    repeated = find_repeated_lines(pages)
    assert "My Course" in repeated
    assert "# / #" in repeated


def test_line_on_few_pages_is_not_detected():
    pages = ["Header\nTheorem 2.1", "Header\nproof", "Header\nlemma", "Header\nend"]
    repeated = find_repeated_lines(pages)
    assert "Theorem #.#" not in repeated


def test_line_repeated_inside_one_page_counts_once():
    # "where" apparaît 3 fois sur la page 1 mais nulle part ailleurs :
    # ce n'est pas un en-tête.
    pages = ["where\nwhere\nwhere", "a", "b", "c"]
    assert "where" not in find_repeated_lines(pages)


def test_too_few_pages_detects_nothing():
    # Sur 2 pages, toute ligne commune dépasserait le seuil de 50 % :
    # on effacerait du vrai contenu. On ne détecte donc rien.
    pages = ["Intro\nshared sentence", "Intro\nshared sentence"]
    assert find_repeated_lines(pages) == set()


def test_math_fragment_in_page_body_is_not_detected():
    # pypdf/PyMuPDF éclatent les formules : un "X" (symbole somme) isolé
    # revient sur presque toutes les pages, mais au milieu du texte.
    # Seules les 5 premières et 5 dernières lignes sont candidates.
    body = "\n".join(f"line {k}" for k in range(5))
    pages = [f"Header\n{body}\nX\n{body}\n{i} / 4" for i in range(1, 5)]
    repeated = find_repeated_lines(pages)
    assert "X" not in repeated
    assert "Header" in repeated


def test_footer_after_two_line_title_is_detected():
    # Cas PowerPoint : titre sur 2 lignes, puis pied de page sur 3 lignes,
    # puis le contenu. Le pied de page est extrait en positions 3 à 5.
    pages = [
        f"Section\nSlide title {i}\nDeep Learning -\nP. Gallinari\n{i}\n"
        + "\n".join(f"content line {k}" for k in range(8))
        for i in range(1, 5)
    ]
    repeated = find_repeated_lines(pages)
    assert {"Deep Learning -", "P. Gallinari", "#"} <= repeated


def test_remove_lines_uses_normalized_form():
    text = "My Course\nreal content\n3 / 76"
    assert remove_lines(text, {"My Course", "# / #"}) == "real content"


# --------------------------------------------------------------------------
# Table des matières
# --------------------------------------------------------------------------
def test_table_of_contents_page_is_detected():
    toc = "\n".join(
        ["Contents", "1 Introduction . . . . . . . . 3", "1.1 Setting . . . . . . . 4",
         "2 Kernels . . . . . . . . . 12", "2.1 Mercer theorem", "3 Boosting ........ 30"]
    )
    assert is_table_of_contents(toc)


def test_mathematical_ellipsis_is_not_a_table_of_contents():
    text = "\n".join(
        ["Let x1, ..., xn be i.i.d. samples.", "Then the empirical mean converges.",
         "We write f(x1), ..., f(xn) for the values.", "This holds almost surely."]
    )
    assert not is_table_of_contents(text)


def test_title_page_with_a_few_toc_lines_is_kept():
    # 1 ligne à points de conduite sur 7 (14 %) : sous le seuil de 20 %.
    text = "\n".join(
        ["Optimization for Machine Learning", "Lecture notes", "Abstract",
         "This course introduces stochastic optimization.", "It covers SGD and variance reduction.",
         "Contents", "1 Introduction . . . . . . . . 3"]
    )
    assert not is_table_of_contents(text)


def test_empty_text_is_not_a_table_of_contents():
    assert not is_table_of_contents("")


# --------------------------------------------------------------------------
# load_pdf (intégration)
# --------------------------------------------------------------------------
def test_load_pdf_returns_pages_with_metadata(make_pdf):
    bodies = [
        "Hoeffding inequality bounds the deviation of a sum",
        "Empirical risk minimization picks the best classifier",
        "Local averaging methods include nearest neighbours rules",
    ]
    path = make_pdf(
        "stat_learning.pdf",
        [f"My Course\n{b}\n{i} / 3" for i, b in enumerate(bodies, start=1)],
    )
    pages = load_pdf(path)

    assert [p.page for p in pages] == [1, 2, 3]  # numérotation à partir de 1
    assert all(p.source == "stat_learning.pdf" for p in pages)
    assert all(p.course == "stat_learning" for p in pages)
    assert "Hoeffding inequality" in pages[0].text
    assert "My Course" not in pages[0].text  # en-tête retiré
    assert "/ 3" not in pages[0].text  # pied de page retiré


def test_load_pdf_drops_near_empty_pages_but_keeps_original_numbers(make_pdf):
    path = make_pdf(
        "slides.pdf",
        [
            "the first page contains enough words to be kept",
            "Figure",
            "the third page also has enough words to stay",
        ],
    )
    pages = load_pdf(path, min_words=5)

    # La page 2 (une figure seule) disparaît, mais la page 3 garde le
    # numéro 3 : c'est ce numéro qui servira aux citations.
    assert [p.page for p in pages] == [1, 3]


def test_load_pdf_drops_table_of_contents_but_keeps_numbers(make_pdf):
    toc = "Contents\n1 Intro . . . . . . . 2\n2 Kernels . . . . . . 3\n3 Boosting . . . . . 4"
    path = make_pdf(
        "notes.pdf",
        [toc, "the first chapter introduces the setting of the course", "kernels are positive definite functions here"],
    )
    pages = load_pdf(path)
    assert [p.page for p in pages] == [2, 3]


def test_page_is_immutable(make_pdf):
    path = make_pdf("c.pdf", ["enough words on this single page here"])
    page = load_pdf(path)[0]
    assert isinstance(page, Page)
    with pytest.raises(dataclasses.FrozenInstanceError):
        page.page = 99


# --------------------------------------------------------------------------
# load_directory
# --------------------------------------------------------------------------
def test_load_directory_reads_all_pdfs_in_sorted_order(make_pdf, tmp_path):
    text = "a sentence with clearly more than five words"
    make_pdf("b_course.pdf", [text])
    make_pdf("a_course.pdf", [text, text])
    (tmp_path / "notes.txt").write_text("not a pdf")

    pages = load_directory(tmp_path)
    assert [(p.source, p.page) for p in pages] == [
        ("a_course.pdf", 1),
        ("a_course.pdf", 2),
        ("b_course.pdf", 1),
    ]


def test_load_directory_uses_subfolder_as_course(make_pdf, tmp_path):
    text = "a sentence with clearly more than five words"
    course_dir = tmp_path / "rdfia"
    course_dir.mkdir()
    pdf = make_pdf("lecture1.pdf", [text])
    pdf.rename(course_dir / "lecture1.pdf")
    make_pdf("notes_stat.pdf", [text])

    pages = load_directory(tmp_path)
    courses = {(p.source, p.course) for p in pages}
    assert courses == {("lecture1.pdf", "rdfia"), ("notes_stat.pdf", "notes_stat")}


def test_load_directory_without_pdf_raises(tmp_path):
    with pytest.raises(ValueError, match="No PDF"):
        load_directory(tmp_path)


def test_load_directory_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_directory(tmp_path / "does_not_exist")