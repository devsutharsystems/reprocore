"""Draw six validation plans subject to crossed document and content constraints."""

import random
from collections import defaultdict

from reprocore.data.wikitext import ArticleDataset

from .heldout_sampling import _draw_example, _screen
from .reproducibility import _validate_sampling
from .sensitivity_sampling import VALIDATION

PLAN_ROLES = {
    "AB1": ("a", "b"),
    "AB2": ("a", "b"),
    "AB3": ("a", "b"),
    "C1": ("c",),
    "C2": ("c",),
    "C3": ("c",),
}
AB_PLANS = ("AB1", "AB2", "AB3")
C_PLANS = ("C1", "C2", "C3")


class SamplingExhausted(ValueError):
    def __init__(self, message, plans):
        super().__init__(message)
        self.plans = plans


def make_crossed_plans(
    dataset: ArticleDataset, corpus_fingerprint: str, sampling: dict
) -> tuple[dict, dict]:
    """Use six seeded streams in order, conditioning on previously accepted draws."""
    size = sampling["batch_size"]
    count = sampling["triplet_count"]
    overlap = sampling["overlap_bytes"]
    max_attempts = sampling["max_attempts_per_plan_index"]
    seeds = [*sampling["ab_seeds"], *sampling["c_seeds"]]
    if (
        len(sampling["ab_seeds"]) != len(AB_PLANS)
        or len(sampling["c_seeds"]) != len(C_PLANS)
        or len(set(seeds)) != len(PLAN_ROLES)
    ):
        raise ValueError("crossed sampling requires six distinct per-plan seeds")
    for seed in seeds:
        _validate_sampling(size, count, seed)
    if type(overlap) is not int or not 1 <= overlap < dataset.span:
        raise ValueError("overlap screen must be between one and the context length")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts_per_plan_index must be positive")

    articles = [article.record() for article in dataset.articles]
    if any(
        not article["document_id"].startswith("validation:") for article in articles
    ):
        raise ValueError("crossed sampling requires official validation articles")
    for key in ("document_id", "full_text_sha256", "retained_text_sha256"):
        if len({article[key] for article in articles}) != len(articles):
            raise ValueError(f"duplicate validation article {key}")
    required = size * sum(map(len, PLAN_ROLES.values()))
    if len(articles) < required:
        raise ValueError(
            f"crossed sampling requires {required} distinct validation articles "
            f"per matched index but has only {len(articles)} eligible articles"
        )

    plans = {
        label: {
            "schema_version": 1,
            "plan": label,
            "seed": seed,
            "split": VALIDATION,
            "corpus_fingerprint": corpus_fingerprint,
            "context_length": dataset.span - 1,
            "batch_size": size,
            "triplet_count": count,
            "overlap_bytes": overlap,
            "triplets": [],
            "rejected_attempts": [],
        }
        for label, seed in zip(PLAN_ROLES, seeds, strict=True)
    }
    streams = {label: random.Random(plan["seed"]) for label, plan in plans.items()}
    windows, contexts, fragments = set(), set(), set()
    uses = defaultdict(list)
    index_checks = []
    for triplet in range(1, count + 1):
        eligible = list(range(len(articles)))
        for label, roles in PLAN_ROLES.items():
            plan = plans[label]
            rng = streams[label]
            for attempt in range(1, max_attempts + 1):
                chosen = rng.sample(eligible, len(roles) * size)
                drawn = [
                    _draw_example(rng, dataset, VALIDATION, article)
                    for article in chosen
                ]
                reasons, new_windows, new_contexts, new_fragments = _screen(
                    drawn, overlap, windows, contexts, fragments
                )
                if not reasons:
                    break
                plan["rejected_attempts"].append(
                    {
                        "triplet": triplet,
                        "attempt": attempt,
                        "windows": [record for record, _ in drawn],
                        "reasons": reasons,
                    }
                )
            else:
                raise SamplingExhausted(
                    f"{label} triplet {triplet} exhausted {max_attempts} attempts "
                    f"with the {required}-article disjointness and {overlap}-byte screen",
                    plans,
                )
            windows.update(new_windows)
            contexts.update(new_contexts)
            fragments.update(new_fragments)
            for article in chosen:
                eligible.remove(article)
            record = {"triplet": triplet, "accepted_attempt": attempt}
            for offset, role in enumerate(roles):
                batch = [
                    entry for entry, _ in drawn[offset * size : (offset + 1) * size]
                ]
                record[f"batch_{role}"] = batch
                for entry in batch:
                    uses[entry["document_id"]].append(
                        {
                            "plan": label,
                            "role": role,
                            "triplet": triplet,
                            **{
                                key: entry[key]
                                for key in (
                                    "index",
                                    "token_start",
                                    "token_end_exclusive",
                                )
                            },
                        }
                    )
            plan["triplets"].append(record)

        documents = {
            label: {
                entry["document_id"]
                for role in roles
                for entry in plans[label]["triplets"][-1][f"batch_{role}"]
            }
            for label, roles in PLAN_ROLES.items()
        }
        distinct = len(set().union(*documents.values()))
        if distinct != required:
            raise ValueError(
                f"crossed document disjointness failed at triplet {triplet}"
            )
        index_checks.append(
            {
                "triplet": triplet,
                "distinct_articles": distinct,
                "crossed_cells": [
                    {
                        "ab_plan": ab,
                        "c_plan": c,
                        "shared_documents": sorted(documents[ab] & documents[c]),
                    }
                    for ab in AB_PLANS
                    for c in C_PLANS
                ],
            }
        )

    return plans, {
        "schema_version": 1,
        "pool": {"articles": len(articles), "windows": len(dataset)},
        "matched_index_checks": index_checks,
        "accepted_windows": len(windows),
        "unique_contexts": len(contexts),
        "distinct_articles": len(uses),
        "repeated_article_draws": len(windows) - len(uses),
        "article_reuse": {
            document: occurrences
            for document, occurrences in sorted(uses.items())
            if len(occurrences) > 1
        },
        "rejected_attempts": {
            label: len(plan["rejected_attempts"]) for label, plan in plans.items()
        },
    }
