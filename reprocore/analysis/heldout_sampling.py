"""Freeze disjoint article-local validation selection and official test windows."""

import random
from collections import Counter, defaultdict
from hashlib import sha256

from reprocore.data.wikitext import PreparedCorpus

from .reproducibility import _validate_sampling

ROLE_SPLITS = {"a": "validation", "b": "validation", "c": "test"}


def _draw_articles(rng, dataset, count, prior_roles):
    fresh, reused = [], []
    for index, article in enumerate(dataset.articles):
        pool = reused if article.document_id in prior_roles else fresh
        pool.append(index)
    fresh_count = min(count, len(fresh))
    indices = rng.sample(fresh, fresh_count) + rng.sample(reused, count - fresh_count)
    rng.shuffle(indices)
    return indices


def _draw_example(rng, dataset, split, article_index):
    index = rng.choice(dataset.document_indices(article_index))
    entry = dataset.example_record(index)
    article = dataset.articles[article_index]
    start, end = entry["token_start"], entry["token_end_exclusive"]
    source = article.content[start:end]
    return {
        **entry,
        "split": split,
        "document_window_index": start // dataset.span,
        "context_sha256": sha256(article.content[start : end - 1]).hexdigest(),
        "source_sha256": sha256(source).hexdigest(),
    }, source


def _screen(examples, overlap_bytes, prior_windows, prior_contexts, prior_fragments):
    windows, contexts, fragments = set(), set(), set()
    reasons = set()
    for entry, source in examples:
        window = entry["split"], entry["index"]
        context = entry["context_sha256"]
        source_fragments = {
            source[start : start + overlap_bytes]
            for start in range(len(source) - overlap_bytes + 1)
        }
        if window in windows or window in prior_windows:
            reasons.add("reused_window")
        if context in contexts or context in prior_contexts:
            reasons.add("duplicate_context")
        if fragments & source_fragments or prior_fragments & source_fragments:
            reasons.add("shared_source_fragment")
        windows.add(window)
        contexts.add(context)
        fragments.update(source_fragments)
    return sorted(reasons), windows, contexts, fragments


def make_heldout_plan(
    corpus: PreparedCorpus,
    *,
    batch_size: int,
    triplet_count: int,
    seed: int,
    overlap_bytes: int,
    max_attempts: int,
) -> dict:
    """Use only article and content identities to screen deterministic triplet draws."""
    _validate_sampling(batch_size, triplet_count, seed)
    if (
        type(overlap_bytes) is not int
        or not 1 <= overlap_bytes <= corpus.context_length
    ):
        raise ValueError("overlap_bytes must be between one and the context length")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")

    datasets = {}
    documents = []
    for split, needed in (("validation", 2 * batch_size), ("test", batch_size)):
        if split not in corpus.datasets:
            raise ValueError(f"cross-split plan requires the official {split} split")
        dataset = datasets[split] = corpus.datasets[split]
        if len(dataset.articles) < needed:
            raise ValueError(
                f"official {split} split requires {needed} distinct articles"
            )
        for article in dataset.articles:
            if not article.document_id.startswith(f"{split}:"):
                raise ValueError(
                    f"article identity is outside the official {split} split"
                )
            documents.append(article.record())
    for field in ("document_id", "full_text_sha256", "retained_text_sha256"):
        if len({document[field] for document in documents}) != len(documents):
            raise ValueError(
                f"duplicate article {field} across selection and test pools"
            )

    rng = random.Random(seed)
    prior_documents = defaultdict(list)
    prior_windows, prior_contexts, prior_fragments = set(), set(), set()
    retries, triplets = [], []
    for triplet_id in range(1, triplet_count + 1):
        for attempt in range(1, max_attempts + 1):
            examples = {}
            for split, dataset in datasets.items():
                roles = [
                    role
                    for role, partition in ROLE_SPLITS.items()
                    if split == partition
                ]
                articles = _draw_articles(
                    rng, dataset, len(roles) * batch_size, prior_documents
                )
                drawn = [
                    _draw_example(rng, dataset, split, article) for article in articles
                ]
                for offset, role in enumerate(roles):
                    examples[role] = drawn[
                        offset * batch_size : (offset + 1) * batch_size
                    ]
            reasons, windows, contexts, fragments = _screen(
                [example for batch in examples.values() for example in batch],
                overlap_bytes,
                prior_windows,
                prior_contexts,
                prior_fragments,
            )
            if not reasons:
                break
            retries.append(
                {"triplet": triplet_id, "attempt": attempt, "reasons": reasons}
            )
        else:
            counts = dict(
                Counter(reason for retry in retries for reason in retry["reasons"])
            )
            raise ValueError(
                f"triplet {triplet_id} exhausted {max_attempts} attempts. "
                f"Sampling rejections so far: {counts}"
            )

        prior_windows.update(windows)
        prior_contexts.update(contexts)
        prior_fragments.update(fragments)
        triplet = {"triplet": triplet_id, "accepted_attempt": attempt}
        for role, batch in examples.items():
            triplet[f"batch_{role}"] = []
            for entry, _ in batch:
                occurrences = prior_documents[entry["document_id"]]
                triplet[f"batch_{role}"].append(
                    {**entry, "prior_document_uses": list(occurrences)}
                )
                occurrences.append({"triplet": triplet_id, "role": role})
        triplets.append(triplet)

    return {
        "schema_version": 1,
        "corpus_fingerprint": corpus.source.corpus_fingerprint,
        "role_splits": ROLE_SPLITS.copy(),
        "context_length": corpus.context_length,
        "batch_size": batch_size,
        "triplet_count": triplet_count,
        "seed": seed,
        "overlap_bytes": overlap_bytes,
        "max_attempts_per_triplet": max_attempts,
        "window_records": {
            "token_ranges": "Half-open article-local positions including the final shifted target.",
            "index": "Zero-based split dataset index.",
            "document_window_index": "Zero-based window index within the article.",
            "example_sha256": "SHA-256 of all tokens as unsigned 16-bit big-endian IDs.",
            "context_sha256": "SHA-256 of the input source bytes.",
            "source_sha256": "SHA-256 of source bytes including the shifted target if it is a byte.",
        },
        "pools": {
            split: {"articles": len(dataset.articles), "windows": len(dataset)}
            for split, dataset in datasets.items()
        },
        "sampling_counts": {
            "drawn_windows": len(prior_windows),
            "distinct_articles": {
                split: sum(
                    document.startswith(f"{split}:") for document in prior_documents
                )
                for split in datasets
            },
            "repeated_article_draws": len(prior_windows) - len(prior_documents),
            "retries": len(retries),
        },
        "article_reuse": {
            document: uses
            for document, uses in sorted(prior_documents.items())
            if len(uses) > 1
        },
        "retries": retries,
        "triplets": triplets,
    }
