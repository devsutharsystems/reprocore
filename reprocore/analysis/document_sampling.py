"""Predetermine auditable gradient minibatch pairs from article-local windows."""

import random
from dataclasses import asdict
from typing import Literal

from reprocore.data.wikitext import ArticleDataset, PreparedCorpus

from .reproducibility import AnalysisSettings

SamplingMode = Literal["distinct_documents", "disjoint_windows"]


def make_pair_plan(
    corpus: PreparedCorpus,
    settings: AnalysisSettings,
    *,
    split: str,
    mode: SamplingMode,
) -> dict:
    """Sample pairs independently conditional on the fixed pool and record exact reuse."""
    if split not in corpus.datasets:
        raise ValueError(f"unknown official split {split!r}")
    dataset: ArticleDataset = corpus.datasets[split]
    size = 2 * settings.batch_size
    if mode == "distinct_documents":
        pool = range(len(dataset.articles))
        sampling = "Uniform distinct articles within each pair, then one uniform window per article."
    elif mode == "disjoint_windows":
        pool = range(len(dataset))
        sampling = "Uniform distinct article-local window indices within each pair."
    else:
        raise ValueError(f"unknown document sampling mode {mode!r}")
    if len(pool) < size:
        raise ValueError(
            f"{mode} requires at least {size} eligible items, got {len(pool)}"
        )

    rng = random.Random(settings.sampling_seed)
    seen_indices, seen_content, seen_documents = set(), set(), set()
    pairs = []
    for pair_id in range(1, settings.pair_count + 1):
        indices = rng.sample(pool, size)
        if mode == "distinct_documents":
            indices = [rng.choice(dataset.document_indices(index)) for index in indices]
        examples = []
        for index in indices:
            entry = dataset.example_record(index)
            content = entry["example_sha256"]
            document = entry["document_id"]
            entry.update(
                index_seen_earlier_in_plan=index in seen_indices,
                content_seen_earlier_in_plan=content in seen_content,
                document_seen_earlier_in_plan=document in seen_documents,
            )
            seen_indices.add(index)
            seen_content.add(content)
            seen_documents.add(document)
            examples.append(entry)
        a, b = examples[: settings.batch_size], examples[settings.batch_size :]
        pairs.append(
            {
                "pair": pair_id,
                "batch_a": a,
                "batch_b": b,
                "shared_documents": sorted(
                    {e["document_id"] for e in a} & {e["document_id"] for e in b}
                ),
                "shared_example_hashes": sorted(
                    {e["example_sha256"] for e in a} & {e["example_sha256"] for e in b}
                ),
                "shared_token_positions": 0,
            }
        )
    return {
        "schema_version": 1,
        "corpus_fingerprint": corpus.source.corpus_fingerprint,
        "split": split,
        "document_count": len(dataset.articles),
        "window_count": len(dataset),
        "context_length": corpus.context_length,
        "settings": {**asdict(settings), "ranks": list(settings.ranks)},
        "sampling_mode": mode,
        "protocol": f"{sampling} Draw fresh pairs with replacement across pairs. "
        "Article-local windows share no token positions. Disjoint examples and source "
        "articles give no guarantee of statistical independence of text or gradients.",
        "example_hash_encoding": "SHA-256 of context and final shifted target, as unsigned 16-bit big-endian IDs.",
        "sampling_counts": {
            "drawn_examples": size * len(pairs),
            "unique_indices": len(seen_indices),
            "unique_example_hashes": len(seen_content),
            "unique_documents": len(seen_documents),
        },
        "pairs": pairs,
    }
