"""The LaTeX of BibTeX files becomes plain text."""

import pytest

from perspicacite.models.latex import bibtex_names, latex_to_text


@pytest.mark.parametrize(
    ("latex", "text"),
    [
        (r"Louis-F{\'e}lix D{\"u}hrkop", "Louis-Félix Dührkop"),
        (r"Garc{\'\i}a, Garc{\'{\i}}a, Garc\'{i}a", "García, García, García"),
        (r"\v{S}ivic {\v S}ivic Fran{\c c}ois Fran\c{c}ois", "Šivic Šivic François François"),
        (r"{\L}ukasz S{\o}ren Stra{\ss}e {\oe}uvre {\aa}", "Łukasz Søren Straße œuvre å"),
        (r"Nguy{\~{\^e}}n Erd{\H{o}}s", "Nguyễn Erdős"),
        (r"{MS/MS}-based {GNPS} networks", "MS/MS-based GNPS networks"),
        (r"$\alpha$-pinene $^{13}$C H$_2$O $x \rightarrow y$", "α-pinene 13C H2O x →y"),
        (r"\textit{Crocus} {\it sativus} \texttt{R}", "Crocus sativus R"),
        (
            r"R\&D: 5\% of a\_b, {\textmu}m, 5\,mm, 10{\textdegree}C",
            "R&D: 5% of a_b, µm, 5 mm, 10°C",
        ),
        (r"Fig.~3 of ~100, 5~mm, 100~200", "Fig. 3 of ~100, 5 mm, 100~200"),
        ("pages 1--9 --- end", "pages 1–9 — end"),
        ("<sup>13</sup>C of <i>Crocus</i> &amp; more", "13C of Crocus & more"),
        ('<span class="x">a</span> <mml:math xmlns:mml="m"><mml:mi>b</mml:mi></mml:math>', "a b"),
        ("if a<b and c>d then i <j> k", "if a<b and c>d then i <j> k"),
        ("a title\n   on two lines", "a title on two lines"),
        ("p < 0.05, q > 3, $5 and $10, a_b, 100%", "p < 0.05, q > 3, $5 and $10, a_b, 100%"),
    ],
)
def test_latex_becomes_plain_text(latex: str, text: str) -> None:
    assert latex_to_text(latex) == text


@pytest.mark.parametrize(
    ("field", "names"),
    [
        (
            r"Nothias, Louis-F{\'e}lix and others",
            [("Louis-Félix Nothias", "Louis-Félix", "Nothias")],
        ),
        (
            "Ada Lovelace and\n  C. Babbage",
            [("Ada Lovelace", "Ada", "Lovelace"), ("C. Babbage", "C.", "Babbage")],
        ),
        ("King, Jr., Martin Luther", [("Martin Luther King Jr.", "Martin Luther", "King")]),
        (
            "{Barnes and Noble} and OpenAI",
            [("Barnes and Noble", None, "Barnes and Noble"), ("OpenAI", None, "OpenAI")],
        ),
        (r"{Institut f{\"u}r Chemie}", [("Institut für Chemie", None, "Institut für Chemie")]),
        ("{Nothias}, {Louis}", [("Louis Nothias", "Louis", "Nothias")]),
        ("", []),
    ],
)
def test_names_of_a_bibtex_field(field: str, names: list[tuple[str, str | None, str]]) -> None:
    assert bibtex_names(field) == names
