"""Which of the knowledge bases found for a question are searched together."""

from types import SimpleNamespace

import pytest

from perspicacite.web.routers.chat import _searched_together


@pytest.mark.parametrize(
    ("models", "searched"),
    [
        (["small", "large", "small"], ["a", "c"]),
        (["large", "small", "large"], ["b"]),
        (["large", "other", "large"], ["a", "c"]),
    ],
    ids=["model of the server", "lower match with it", "nobody has it"],
)
def test_one_model_is_searched(models, searched):
    metas = [SimpleNamespace(embedding_model=model) for model in models]
    assert _searched_together(["a", "b", "c"], metas, "small|fallback") == searched
