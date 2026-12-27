"""Which chunks of a knowledge base hold the words of a question."""

import math
import re
from array import array
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np

# The usual values of BM25: how soon a repeated word stops adding, and what a long chunk loses.
_SATURATION = 1.5
_LENGTH_EFFECT = 0.75


def words_of(text: str) -> list[str]:
    """Return the words of a text in lower case, without the signs around them."""
    return re.findall(r"\w+", text.lower())


class WordIndex:
    """The words of the chunks of one collection."""

    def __init__(self, ids: list[str], texts: Iterable[str]) -> None:
        self.ids = ids
        self.row_of = {chunk_id: row for row, chunk_id in enumerate(ids)}
        self._numbers: dict[str, int] = {}
        words, rows, times, lengths = array("i"), array("i"), array("i"), array("i")
        for row, text in enumerate(texts):
            counts = Counter(words_of(text))
            lengths.append(counts.total())
            for word, count in counts.items():
                words.append(self._numbers.setdefault(word, len(self._numbers)))
                rows.append(row)
                times.append(count)
        numbers, chunk_rows = np.array(words, dtype=np.int32), np.array(rows, dtype=np.int32)
        relative_length = np.array(lengths) / max(np.mean(lengths), 1) if lengths else np.zeros(0)
        held_back = 1 - _LENGTH_EFFECT + _LENGTH_EFFECT * relative_length[chunk_rows]
        weights = np.array(times) / (np.array(times) + _SATURATION * held_back)

        # The chunks of a word stand side by side, from its start to that of the next word.
        order = np.argsort(numbers, kind="stable")
        self._rows = chunk_rows[order]
        self._weights = weights[order].astype(np.float32)
        self._starts = np.append(0, np.cumsum(np.bincount(numbers, minlength=len(self._numbers))))

    def _span(self, word: str) -> slice:
        number = self._numbers.get(word)
        if number is None:
            return slice(0, 0)
        return slice(int(self._starts[number]), int(self._starts[number + 1]))

    def chunks_with(self, word: str) -> int:
        """Return how many chunks hold a word."""
        span = self._span(word)
        return span.stop - span.start

    def shares(self, rarity: dict[str, float]) -> np.ndarray:
        """Return for each chunk the share of the question that its words make, from 0 to 1.

        ``rarity`` gives what each word of the question counts for (see ``rarity_of_words``).
        """
        held = np.zeros(len(self.ids), dtype=np.float32)
        for word, weight in rarity.items():
            span = self._span(word)
            held[self._rows[span]] += weight * self._weights[span]
        return held / max(sum(rarity.values()), 1e-9)


def rarity_of_words(question: str, indexes: Sequence[WordIndex]) -> dict[str, float]:
    """Return what each word of a question counts for: the fewer chunks hold it, the more.

    A word that no chunk holds counts the most. A question in another language than the papers
    then shares little with any of them, and its few chance words do not decide.
    """
    total = sum(len(index.ids) for index in indexes)
    held = {word: sum(i.chunks_with(word) for i in indexes) for word in words_of(question)}
    return {
        word: math.log(1 + (total - count + 0.5) / (count + 0.5)) for word, count in held.items()
    }
