"""Non-GitHub links retain the repository host. Do not repair broken paths."""

from perspicacite.curation.observations import repositories


def test_keep_registry_names_and_nested_gitlab_paths_distinct():
    text = (
        "https://gitlab.com/group/subgroup/tool. https://bitbucket.org/group/tool/ "
        "https://cran.r-project.org/package=Example.R. https://github.com/group/tool "
        "https://bioconductor.org/packages/Example/"
    )
    hits = list(repositories(text))
    assert len({name for name, _, _ in hits}) == len(hits) == 5
    for _, literal, start in hits:
        assert text.startswith(literal, start) and not literal.endswith(".")
    assert hits[0][1].endswith("group/subgroup/tool")


def test_line_breaks_and_data_dois_do_not_create_truncated_projects():
    text = "https://github.com/test/a- bc. https://zenodo.org/record/12345"
    assert not list(repositories(text))
