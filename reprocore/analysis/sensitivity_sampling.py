"""Verify historical window identities and sample matched validation targets."""

import random
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from reprocore.data.wikitext import ArticleDataset

from .heldout_sampling import ROLE_SPLITS, _screen
from .multiseed import _verified_json
from .reproducibility import _validate_sampling

SELECTIONS = ("S8", "S9")
VALIDATION = "validation"


def _window(dataset, articles, index):
    if type(index) is not int:
        raise ValueError("window index must be an integer")
    record = dataset.example_record(index)
    start, end = record["token_start"], record["token_end_exclusive"]
    content = articles[record["document_id"]].content
    source = content[start:end]
    return {
        **record,
        "split": VALIDATION,
        "document_window_index": start // dataset.span,
        "context_sha256": sha256(content[start : end - 1]).hexdigest(),
        "source_sha256": sha256(source).hexdigest(),
    }, source


def load_selection_plan(
    path: Path,
    expected_hash: str,
    label: str,
    dataset: ArticleDataset,
    *,
    corpus_fingerprint: str,
    seed: int,
    batch_size: int,
    triplet_count: int,
    overlap_bytes: int,
) -> dict:
    """Check file and validation-window provenance without reading the test shard."""
    plan = _verified_json(path, expected_hash)
    expected = {
        "schema_version": 1,
        "corpus_fingerprint": corpus_fingerprint,
        "context_length": dataset.span - 1,
        "seed": seed,
        "batch_size": batch_size,
        "triplet_count": triplet_count,
        "overlap_bytes": overlap_bytes,
    }
    pool = {"articles": len(dataset.articles), "windows": len(dataset)}
    if label == "S8":
        expected.update(
            split=VALIDATION,
            document_count=pool["articles"],
            window_count=pool["windows"],
        )
        roles = ("a", "b", "c")  # Historical validation C is screened out of new C.
    elif label == "S9":
        expected["role_splits"] = ROLE_SPLITS
        if plan["pools"][VALIDATION] != pool:
            raise ValueError("S9 validation pool differs from the verified corpus")
        roles = ("a", "b")
    else:
        raise ValueError(f"unknown historical selection protocol {label}")
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError(f"{label} sampling plan has incompatible {key}")
    if [triplet["triplet"] for triplet in plan["triplets"]] != list(
        range(1, triplet_count + 1)
    ):
        raise ValueError(
            f"{label} triplet IDs or ordering differ from the fixed design"
        )

    articles = {article.document_id: article for article in dataset.articles}
    optional = (
        {"split", "document_window_index", "source_sha256"} if label == "S8" else set()
    )
    for triplet in plan["triplets"]:
        documents = set()
        for role in roles:
            entries = triplet[f"batch_{role}"]
            if len(entries) != batch_size:
                raise ValueError(f"{label} batch {role} has unexpected size")
            for entry in entries:
                try:
                    record, _ = _window(dataset, articles, entry["index"])
                except IndexError as exc:
                    raise ValueError(
                        f"{label} window index is outside validation"
                    ) from exc
                if not record["document_id"].startswith("validation:") or any(
                    entry.get(key) != value
                    for key, value in record.items()
                    if key not in optional or key in entry
                ):
                    raise ValueError(f"{label} window differs from validation: {entry}")
                if record["document_id"] in documents:
                    raise ValueError(f"{label} triplet repeats a source article")
                documents.add(record["document_id"])
    return plan


def make_validation_c_plan(
    dataset: ArticleDataset,
    plans: dict,
    *,
    corpus_fingerprint: str,
    seed: int,
    batch_size: int,
    triplet_count: int,
    overlap_bytes: int,
    max_attempts: int,
) -> dict:
    """Draw C against the two verified A/B plans, before looking at gradients."""
    _validate_sampling(batch_size, triplet_count, seed)
    if type(overlap_bytes) is not int or not 1 <= overlap_bytes < dataset.span:
        raise ValueError("overlap_bytes must be between one and the context length")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    articles = {article.document_id: article for article in dataset.articles}
    records = [article.record() for article in dataset.articles]
    if any(not key.startswith("validation:") for key in articles) or any(
        len({entry[field] for entry in records}) != len(records)
        for field in ("document_id", "full_text_sha256", "retained_text_sha256")
    ):
        raise ValueError(
            "C requires unique official validation article identities and content"
        )

    historical_uses = defaultdict(list)
    historical_windows = []
    forbidden = defaultdict(set)
    for label in SELECTIONS:
        for triplet in plans[label]["triplets"]:
            triplet_id = triplet["triplet"]
            for role in ("a", "b", "c") if label == "S8" else ("a", "b"):
                for entry in triplet[f"batch_{role}"]:
                    document = entry["document_id"]
                    historical_uses[document].append(
                        {"protocol": label, "triplet": triplet_id, "role": role}
                    )
                    historical_windows.append(
                        _window(dataset, articles, entry["index"])
                    )
                    if role in ("a", "b"):
                        forbidden[triplet_id].add(document)

    _, windows, contexts, fragments = _screen(
        historical_windows, overlap_bytes, set(), set(), set()
    )
    rng = random.Random(seed)
    uses = defaultdict(list)
    triplets, retries = [], []
    for triplet_id in range(1, triplet_count + 1):
        fresh, reused = [], []
        for index, article in enumerate(dataset.articles):
            document = article.document_id
            if document not in forbidden[triplet_id]:
                (reused if document in uses else fresh).append(index)
        if len(fresh) + len(reused) < batch_size:
            raise ValueError(
                f"validation C triplet {triplet_id} requires {batch_size} distinct articles "
                f"outside both A/B selections; only {len(fresh) + len(reused)} eligible"
            )
        fresh_count = min(len(fresh), batch_size)
        for attempt in range(1, max_attempts + 1):
            chosen = rng.sample(fresh, fresh_count) + rng.sample(
                reused, batch_size - fresh_count
            )
            rng.shuffle(chosen)
            drawn = [
                _window(dataset, articles, rng.choice(dataset.document_indices(index)))
                for index in chosen
            ]
            reasons, new_windows, new_contexts, new_fragments = _screen(
                drawn, overlap_bytes, windows, contexts, fragments
            )
            if not reasons:
                break
            retries.append(
                {"triplet": triplet_id, "attempt": attempt, "reasons": reasons}
            )
        else:
            raise ValueError(
                f"validation C triplet {triplet_id} exhausted {max_attempts} attempts "
                f"with distinct articles outside both A/B selections and the "
                f"{overlap_bytes}-byte content screen"
            )
        windows.update(new_windows)
        contexts.update(new_contexts)
        fragments.update(new_fragments)
        batch = []
        for entry, _ in drawn:
            document = entry["document_id"]
            occurrences = uses[document]
            batch.append(
                {
                    **entry,
                    "prior_c_triplets": list(occurrences),
                    "historical_article_uses": historical_uses.get(document, []),
                }
            )
            occurrences.append(triplet_id)
        triplets.append(
            {
                "triplet": triplet_id,
                "excluded_ab_documents": sorted(forbidden[triplet_id]),
                "accepted_attempt": attempt,
                "batch_c": batch,
            }
        )

    return {
        "schema_version": 1,
        "split": VALIDATION,
        "corpus_fingerprint": corpus_fingerprint,
        "context_length": dataset.span - 1,
        "batch_size": batch_size,
        "triplet_count": triplet_count,
        "seed": seed,
        "overlap_bytes": overlap_bytes,
        "max_attempts_per_triplet": max_attempts,
        "pool": {"articles": len(articles), "windows": len(dataset)},
        "sampling_counts": {
            "drawn_windows": batch_size * triplet_count,
            "distinct_articles": len(uses),
            "repeated_article_draws": batch_size * triplet_count - len(uses),
            "retries": len(retries),
        },
        "article_reuse": {
            document: ids for document, ids in sorted(uses.items()) if len(ids) > 1
        },
        "retries": retries,
        "triplets": triplets,
    }
