"""Predetermine auditable gradient minibatch pairs from article-local windows."""

import random
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from typing import Literal

from reprocore.data.wikitext import SPLITS, ArticleDataset, PreparedCorpus

from .reproducibility import AnalysisSettings, _validate_sampling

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


def make_triplet_plan(
    corpus: PreparedCorpus,
    *,
    split: str,
    batch_size: int,
    triplet_count: int,
    seed: int,
) -> dict:
    """Draw six (or 3 * batch_size) distinct articles per triplet before analysis."""
    _validate_sampling(batch_size, triplet_count, seed)
    if split not in SPLITS or split not in corpus.datasets:
        raise ValueError(f"unknown official split {split!r}")
    dataset = corpus.datasets[split]
    size = 3 * batch_size
    pool = range(len(dataset.articles))
    article_records = [article.record() for article in dataset.articles]
    for key in ("document_id", "full_text_sha256", "retained_text_sha256"):
        if len({record[key] for record in article_records}) != len(pool):
            raise ValueError(
                f"duplicate article identity or content ({key}) in {split}"
            )
    if len(pool) < size:
        raise ValueError(
            f"triplets require at least {size} distinct articles, got {len(pool)}"
        )

    rng = random.Random(seed)
    prior_document_roles = defaultdict(set)
    seen_indices, seen_contexts = set(), set()
    triplets = []
    for triplet_id in range(1, triplet_count + 1):
        for attempt in range(1, 1025):
            examples = []
            for article_index in rng.sample(pool, size):
                index = rng.choice(dataset.document_indices(article_index))
                entry = dataset.example_record(index)
                # The input excludes the final shifted target. EOD only occurs
                # as that final target, so these bytes encode all input tokens.
                content = dataset.articles[article_index].content
                context = content[
                    entry["token_start"] : entry["token_end_exclusive"] - 1
                ]
                entry["context_sha256"] = sha256(context).hexdigest()
                examples.append(entry)
            if len({entry["context_sha256"] for entry in examples}) == size:
                break
        else:
            raise ValueError(
                f"cannot draw triplet {triplet_id} with {size} distinct contexts after 1024 attempts"
            )

        triplet = {"triplet": triplet_id, "duplicate_context_rejections": attempt - 1}
        for offset, role in enumerate(("a", "b", "c")):
            entries = examples[offset * batch_size : (offset + 1) * batch_size]
            for entry in entries:
                index, document = entry["index"], entry["document_id"]
                context_hash = entry["context_sha256"]
                entry.update(
                    index_seen_earlier_in_plan=index in seen_indices,
                    context_seen_earlier_in_plan=context_hash in seen_contexts,
                    document_roles_in_earlier_triplets=sorted(
                        prior_document_roles[document]
                    ),
                )
            triplet[f"batch_{role}"] = entries
        for role in ("a", "b", "c"):
            for entry in triplet[f"batch_{role}"]:
                seen_indices.add(entry["index"])
                seen_contexts.add(entry["context_sha256"])
                prior_document_roles[entry["document_id"]].add(role)
        triplets.append(triplet)
    return {
        "schema_version": 1,
        "corpus_fingerprint": corpus.source.corpus_fingerprint,
        "split": split,
        "batch_size": batch_size,
        "triplet_count": triplet_count,
        "seed": seed,
        "context_length": corpus.context_length,
        "document_count": len(pool),
        "window_count": len(dataset),
        "protocol": "Uniform ordered draw of distinct articles, then one uniform window per article. "
        "Redraw the entire triplet if any input contexts have identical bytes. Ranges are "
        "half-open and include the final target. A and B select; C evaluates. Draw fresh "
        "triplets with replacement across triplets, including reuse across roles.",
        "sampling_counts": {
            "drawn_examples": size * triplet_count,
            "unique_indices": len(seen_indices),
            "unique_contexts": len(seen_contexts),
            "unique_documents": len(prior_document_roles),
            "duplicate_context_rejections": sum(
                t["duplicate_context_rejections"] for t in triplets
            ),
        },
        "triplets": triplets,
    }
