"""Pinned WikiText-2 shards and deterministic article-local language-model windows."""

import json
import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
from itertools import accumulate, chain
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .dataset import _validate_integer
from .tokenizer import ByteTokenizer

WIKITEXT_REPOSITORY = "https://huggingface.co/datasets/Salesforce/wikitext"
WIKITEXT_VARIANT = "wikitext-2-raw-v1"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SPLITS = ("train", "validation", "test")
_SHARDS = {
    "train": (
        36718,
        "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    ),
    "validation": (
        3760,
        "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    ),
    "test": (4358, "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
}
_TITLE = re.compile(r"= (?![= ])(.+?) =")
_PREPROCESSING = {
    "version": 1,
    "articles": "Single-equals headings framed by blank rows start articles; "
    "unframed matches and nested headings stay in the body. "
    "Normalize CRLF and CR to LF; join ordered rows with LF; strip outer whitespace.",
    "duplicates": "Keep the first exact full-text or retained-prefix occurrence in "
    "test, validation, train priority and original row order. Scan all splits before quotas.",
    "limits": "Keep the first usable articles in each official split; take UTF-8 prefixes "
    "ending at a code point. Drop articles without a body or a complete window.",
    "tokenizer": "Literal UTF-8 byte IDs 0–255; append EOD 256 only to untruncated articles.",
    "windows": "Within an article, stride context_length + 1 including the shifted target. "
    "Drop incomplete tails and never share token positions between windows.",
}


@dataclass(frozen=True)
class WikitextSource:
    """Immutable upstream revision and configurable size limits for the prepared corpus."""

    source: Literal["wikitext-2-raw-v1"]
    revision: str
    max_documents_per_split: int
    max_bytes_per_document: int
    corpus_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if self.source != WIKITEXT_VARIANT or self.revision != WIKITEXT_REVISION:
            raise ValueError("dataset must use the pinned WikiText-2 raw revision")
        _validate_integer("max_documents_per_split", self.max_documents_per_split, 1)
        _validate_integer("max_bytes_per_document", self.max_bytes_per_document, 1)
        if self.corpus_fingerprint is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.corpus_fingerprint
        ):
            raise ValueError("corpus_fingerprint must be a SHA-256 hex digest")


@dataclass(frozen=True)
class Article:
    """An article identified by its official split and zero-based title row."""

    document_id: str
    title: str
    title_row: int
    full_text_sha256: str
    content: bytes
    truncated: bool

    @property
    def token_count(self) -> int:
        return len(self.content) + int(not self.truncated)

    def record(self) -> dict:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "title_row": self.title_row,
            "full_text_sha256": self.full_text_sha256,
            "retained_text_sha256": sha256(self.content).hexdigest(),
            "retained_utf8_bytes": len(self.content),
            "token_count": self.token_count,
            "truncated": self.truncated,
        }


class ArticleDataset(Dataset[tuple[Tensor, Tensor]]):
    """Map each window to an article and half-open byte-token range."""

    def __init__(self, articles: tuple[Article, ...], context_length: int) -> None:
        self.articles = articles
        self.span = context_length + 1
        self._ends = tuple(accumulate(a.token_count // self.span for a in articles))
        if (
            not self._ends
            or self._ends[0] == 0
            or any(a == b for a, b in zip(self._ends, self._ends[1:]))
        ):
            raise ValueError("articles must each provide a complete window")

    def __len__(self) -> int:
        return self._ends[-1]

    def document_indices(self, article_index: int) -> range:
        start = self._ends[article_index - 1] if article_index else 0
        return range(start, self._ends[article_index])

    def _locate(self, index: int) -> tuple[Article, int, int]:
        if not 0 <= index < len(self):
            raise IndexError(f"window index out of range: {index}")
        document = bisect_right(self._ends, index)
        start = (index - self.document_indices(document).start) * self.span
        return self.articles[document], start, start + self.span

    def _window(self, index: int) -> tuple[Article, int, int, list[int]]:
        article, start, end = self._locate(index)
        tokens = list(article.content[start:end])
        if end > len(article.content):
            tokens.append(ByteTokenizer.eod_token_id)
        return article, start, end, tokens

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        _, _, _, tokens = self._window(index)
        return (
            torch.tensor(tokens[:-1], dtype=torch.long, device="cpu"),
            torch.tensor(tokens[1:], dtype=torch.long, device="cpu"),
        )

    def example_record(self, index: int) -> dict:
        article, start, end, tokens = self._window(index)
        encoded = b"".join(token.to_bytes(2, "big") for token in tokens)
        return {
            "index": index,
            "document_id": article.document_id,
            "token_start": start,
            "token_end_exclusive": end,
            "example_sha256": sha256(encoded).hexdigest(),
        }


@dataclass(frozen=True)
class PreparedCorpus:
    source: WikitextSource
    context_length: int
    datasets: Mapping[str, ArticleDataset]
    manifest: dict


def _article_texts(rows: Iterable[str]) -> Iterable[tuple[int, str, str | None]]:
    def normalize(row: str) -> str:
        if not isinstance(row, str):
            raise TypeError("expected a text row")
        return row.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")

    normalized = map(normalize, rows)
    previous, current = "", next(normalized, "")
    title = None
    title_row, heading, body = 0, "", []
    for index, following in enumerate(chain(normalized, ("",))):
        framed = not previous.strip() and not following.strip()
        match = _TITLE.fullmatch(current.strip()) if framed else None
        if match:
            if title is not None:
                yield title_row, title, _join_article(heading, body)
            title, title_row, heading, body = match[1], index, current, []
        elif title is not None:
            body.append(current)
        elif current.strip():
            raise ValueError(f"nonblank text before first article title at row {index}")
        previous, current = current, following
    if title is not None:
        yield title_row, title, _join_article(heading, body)


def _join_article(heading: str, body: list[str]) -> str | None:
    text = "\n".join(body).rstrip()
    return f"{heading}\n{text}".strip() if text.strip() else None


def _json_digest(value: dict) -> str:
    serialized = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return sha256(serialized.encode("ascii")).hexdigest()


def prepare_corpus(
    split_rows: Mapping[str, Iterable[str]],
    source: WikitextSource,
    context_length: int,
    *,
    shards: Mapping[str, dict] | None = None,
) -> PreparedCorpus:
    """Prepare official partitions from ordered rows without fetching anything."""
    if set(split_rows) != set(SPLITS):
        raise ValueError(
            "WikiText requires exactly the official train, validation and test splits"
        )
    return _prepare_partitions(split_rows, source, context_length, SPLITS, shards)


def _prepare_partitions(
    split_rows: Mapping[str, Iterable[str]],
    source: WikitextSource,
    context_length: int,
    splits: tuple[str, ...],
    shards: Mapping[str, dict] | None,
) -> PreparedCorpus:
    _validate_integer("context_length", context_length, 1)
    seen_full, seen_retained = set(), set()
    datasets, partition_records = {}, {}
    for split in reversed(splits):
        articles = []
        counts = {
            "title_rows": 0,
            "empty_articles": 0,
            "duplicate_articles": 0,
            "short_articles": 0,
            "limited_articles": 0,
        }
        for title_row, title, text in _article_texts(split_rows[split]):
            counts["title_rows"] += 1
            if text is None:
                counts["empty_articles"] += 1
                continue
            full = text.encode("utf-8")
            # Remove a partial trailing code point from the prefix, if present.
            prefix = (
                full[: source.max_bytes_per_document]
                .decode("utf-8", errors="ignore")
                .encode("utf-8")
            )
            full_hash, prefix_hash = (
                sha256(full).hexdigest(),
                sha256(prefix).hexdigest(),
            )
            duplicate = full_hash in seen_full or prefix_hash in seen_retained
            seen_full.add(full_hash)
            seen_retained.add(prefix_hash)
            if duplicate:
                counts["duplicate_articles"] += 1
                continue
            article = Article(
                f"{split}:{title_row}",
                title,
                title_row,
                full_hash,
                prefix,
                full != prefix,
            )
            if article.token_count <= context_length:
                counts["short_articles"] += 1
                continue
            if len(articles) == source.max_documents_per_split:
                counts["limited_articles"] += 1
                continue
            articles.append(article)
        if not articles:
            raise ValueError(f"official {split} split has no usable article windows")
        dataset = ArticleDataset(tuple(articles), context_length)
        records = [article.record() for article in articles]
        datasets[split] = dataset
        partition_records[split] = {
            **counts,
            "document_count": len(articles),
            "token_count": sum(article.token_count for article in articles),
            "window_count": len(dataset),
            "target_token_count": len(dataset) * context_length,
            "content_sha256": _json_digest({"articles": records}),
            "articles": records,
        }

    identity = {k: v for k, v in asdict(source).items() if k != "corpus_fingerprint"}
    manifest = {
        "schema_version": 1,
        "repository": WIKITEXT_REPOSITORY,
        **identity,
        "context_length": context_length,
        "preprocessing": _PREPROCESSING,
        "shards": dict(shards) if shards is not None else {},
        "splits": {split: partition_records[split] for split in splits},
    }
    fingerprint = _json_digest(manifest)
    if source.corpus_fingerprint not in (None, fingerprint):
        raise ValueError(
            "prepared corpus fingerprint differs from the configured fingerprint"
        )
    return PreparedCorpus(
        replace(source, corpus_fingerprint=fingerprint),
        context_length,
        datasets,
        {**manifest, "corpus_fingerprint": fingerprint},
    )


def load_wikitext(
    directory: Path, source: WikitextSource, context_length: int
) -> PreparedCorpus:
    """Verify exact pinned Parquet files, then reconstruct documents by official split."""
    rows, shards = _read_shards(directory, source, SPLITS)
    return prepare_corpus(rows, source, context_length, shards=shards)


def load_wikitext_train_validation(
    directory: Path, source: WikitextSource, context_length: int, reference: dict
) -> PreparedCorpus:
    """Verify the exploratory partitions against an audited full-corpus manifest."""
    fingerprint = reference.get("corpus_fingerprint")
    identity = {k: v for k, v in reference.items() if k != "corpus_fingerprint"}
    if fingerprint != source.corpus_fingerprint or fingerprint != _json_digest(
        identity
    ):
        raise ValueError(
            "reference manifest does not match the pinned corpus fingerprint"
        )

    splits = ("train", "validation")
    rows, shards = _read_shards(directory, source, splits)
    subset = _prepare_partitions(
        rows, replace(source, corpus_fingerprint=None), context_length, splits, shards
    )
    expected = {
        **identity,
        "shards": {split: identity["shards"][split] for split in splits},
        "splits": {split: identity["splits"][split] for split in splits},
    }
    if {
        k: v for k, v in subset.manifest.items() if k != "corpus_fingerprint"
    } != expected:
        raise ValueError(
            "reconstructed train/validation partitions differ from the reference"
        )
    return PreparedCorpus(
        source,
        context_length,
        subset.datasets,
        {
            **expected,
            "corpus_fingerprint": fingerprint,
            "train_validation_fingerprint": subset.source.corpus_fingerprint,
            "verified_partitions": list(splits),
            "test_shard_opened": False,
        },
    )


def _read_shards(
    directory: Path, source: WikitextSource, splits: tuple[str, ...]
) -> tuple[dict, dict]:
    try:
        from pyarrow import BufferReader
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise ValueError(
            "WikiText-2 loading requires the optional pilot dependencies"
        ) from exc

    rows, shards = {}, {}
    for split in splits:
        expected_rows, expected_hash = _SHARDS[split]
        filename = f"{split}-00000-of-00001.parquet"
        path = directory / filename
        # Read the same verified bytes that are passed to the parser.
        content = path.read_bytes()
        if sha256(content).hexdigest() != expected_hash:
            raise ValueError(f"pinned WikiText-2 shard SHA-256 mismatch: {path}")
        parquet = ParquetFile(BufferReader(content))
        if parquet.metadata.num_rows != expected_rows:
            raise ValueError(f"unexpected WikiText-2 row count: {path}")
        rows[split] = (
            row
            for batch in parquet.iter_batches(columns=["text"], use_threads=False)
            for row in batch.column(0).to_pylist()
        )
        shards[split] = {
            "filename": filename,
            "url": f"{WIKITEXT_REPOSITORY}/resolve/{source.revision}/{source.source}/{filename}",
            "size_bytes": len(content),
            "rows": expected_rows,
            "sha256": expected_hash,
        }
    return rows, shards


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
