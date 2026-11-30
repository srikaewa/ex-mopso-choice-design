from td_mopso_revised.paper_check import check

ALLOW = {"100", "300", "500", "0.95"}


def _doc(abstract="", results="", method=""):
    return ("\\begin{abstract}\n" + abstract + "\n\\end{abstract}\n\\section{Method}\n" + method +
            "\n\\section{Results}\n" + results + "\n\\appendix\nAppendix 7.7 text\n")


def test_unmacroed_number_in_results_fails():
    problems = check(_doc(results="EX-MOPSO reached a hypervolume of 0.917 in urban commute."), "", ALLOW)
    assert any("0.917" in p for p in problems)


def test_unmacroed_number_in_abstract_fails():
    assert check(_doc(abstract="It is 12 percent better."), "", ALLOW)


def test_macro_numbers_pass():
    assert check(_doc(results="Hypervolume was \\RHvUrban{} (\\RSizeUrban{} members)."), "\\newcommand{\\RHvUrban}{0.917}", ALLOW) == []


def test_allowlisted_literals_pass():
    assert check(_doc(results="We used $N=300$ respondents and a 0.95 threshold."), "", ALLOW) == []


def test_numbers_outside_checked_sections_pass():
    assert check(_doc(method="We used 16 draws and 4,824 evaluations."), "", ALLOW) == []


def test_numbers_inside_citations_labels_refs_are_ignored():
    text = _doc(results="See \\citet{Smith2020} and Table~\\ref{tab:r2}\\label{fig:a1} \\includegraphics[width=0.9\\linewidth]{fig3.pdf}.")
    assert check(text, "", ALLOW) == []


def test_comments_are_ignored():
    assert check(_doc(results="Text % 12.5 is a comment\nmore"), "", ALLOW) == []


def test_percent_and_decimal_forms_detected():
    problems = check(_doc(results="A gain of 16.8\\% and 3 scenarios."), "", ALLOW)
    assert any("16.8" in p for p in problems) and any("3" == p.split(":")[-1].strip() or "3 " in p for p in problems)
