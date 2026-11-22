"""Deterministic tokenizer, dataset, loader, and transformer integration tests."""

from collections import Counter

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import RandomSampler

from reprocore.data import (
    ByteTokenizer,
    DataConfig,
    NextTokenDataset,
    create_dataloaders,
    split_documents,
)
from reprocore.models.transformer import Transformer, TransformerConfig


@pytest.mark.parametrize("text", ["Hello, ReproCore!\n", "café 東京 🧪", ""])
def test_tokenizer_round_trip(text: str) -> None:
    tokenizer = ByteTokenizer()
    ids = tokenizer.encode(text)

    assert ids == list(text.encode("utf-8"))
    assert tokenizer.decode(iter(ids)) == text


@pytest.mark.parametrize(
    "token_id, error",
    [(-1, ValueError), (257, ValueError), (65.0, TypeError), (True, TypeError)],
)
def test_decode_rejects_invalid_token_ids(
    token_id: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="position 1"):
        ByteTokenizer().decode([65, token_id])


def test_decode_rejects_invalid_utf8() -> None:
    with pytest.raises(UnicodeDecodeError):
        ByteTokenizer().decode([0xC3])


def test_tokenizer_special_tokens() -> None:
    tokenizer = ByteTokenizer()
    eod = tokenizer.eod_token_id

    assert tokenizer.vocab_size == 257
    assert eod == 256
    assert tokenizer.encode("", add_eod=True) == [eod]
    text = "Literal <|eod|> marker"
    ids = tokenizer.encode(text, add_eod=True)
    assert ids == list(text.encode("utf-8")) + [eod]
    with pytest.raises(ValueError, match="skip_special_tokens"):
        tokenizer.decode(ids)
    assert tokenizer.decode([eod, *ids], skip_special_tokens=True) == text
    assert tokenizer.decode([eod], skip_special_tokens=True) == ""


def test_tokenizer_is_deterministic() -> None:
    text = "ñ\n你好"
    expected = [195, 177, 10, 228, 189, 160, 229, 165, 189, 256]
    tokenizer = ByteTokenizer()

    assert tokenizer.encode(text, add_eod=True) == expected
    assert tokenizer.encode(text, add_eod=True) == expected
    assert ByteTokenizer().encode(text, add_eod=True) == expected


def test_dataset_shifts_targets_and_drops_incomplete_tail() -> None:
    dataset = NextTokenDataset(["abcdefgh"], context_length=3)

    assert len(dataset) == 2
    assert [(x.tolist(), y.tolist()) for x, y in dataset] == [
        ([97, 98, 99], [98, 99, 100]),
        ([100, 101, 102], [101, 102, 103]),
    ]
    with pytest.raises(IndexError, match="window index"):
        dataset[2]


def test_dataset_shapes_and_dtypes() -> None:
    input_ids, targets = NextTokenDataset(["🧪"], context_length=3)[0]

    for tensor in (input_ids, targets):
        assert tensor.shape == (3,)
        assert tensor.dtype == torch.long
        assert tensor.device.type == "cpu"
        assert ((0 <= tensor) & (tensor < ByteTokenizer.vocab_size)).all()


def test_dataset_document_boundaries() -> None:
    dataset = NextTokenDataset(["ab", "cd", ""], context_length=2)
    eod = ByteTokenizer.eod_token_id

    assert [(x.tolist(), y.tolist()) for x, y in dataset] == [
        ([97, 98], [98, eod]),
        ([eod, 99], [99, 100]),
        ([100, eod], [eod, eod]),
    ]


def test_next_token_alignment_across_eod() -> None:
    dataset = NextTokenDataset(["ab", "cd"], context_length=5)
    eod = ByteTokenizer.eod_token_id

    assert len(dataset) == 1
    input_ids, targets = dataset[0]
    assert input_ids.tolist() == [ord("a"), ord("b"), eod, ord("c"), ord("d")]
    assert targets.tolist() == [ord("b"), eod, ord("c"), ord("d"), eod]


def test_split_is_deterministic_and_preserves_relative_order() -> None:
    documents = [f"Document {letter}" for letter in "qwertyuiopasdfghjklz"]
    original_positions = {document: index for index, document in enumerate(documents)}
    train, validation = split_documents(documents, validation_ratio=0.35, seed=13)

    assert (train, validation) == split_documents(
        tuple(documents), validation_ratio=0.35, seed=13
    )
    assert len(train) == 13
    assert len(validation) == 7
    train_positions = [original_positions[document] for document in train]
    validation_positions = [original_positions[document] for document in validation]
    assert train_positions == sorted(train_positions)
    assert validation_positions == sorted(validation_positions)
    assert (train, validation) != split_documents(
        documents, validation_ratio=0.35, seed=14
    )


def test_split_keeps_duplicates_together_without_losing_documents() -> None:
    documents = ["a", "b", "c", "a", "d", "b", "c"]
    train, validation = split_documents(documents, validation_ratio=0.01, seed=13)

    assert set(train).isdisjoint(validation)
    assert len(set(validation)) == 1
    assert Counter(train + validation) == Counter(documents)


def test_loaders_reproduce_batch_order() -> None:
    documents = ["abcd", "efgh", "ijkl", "mnop", "qrst", "uvwx"]
    config = DataConfig(context_length=2, batch_size=3, validation_ratio=0.4, seed=7)
    train, validation = create_dataloaders(documents, config)
    other_train, other_validation = create_dataloaders(documents, config)

    assert train.num_workers == validation.num_workers == 0
    assert isinstance(train.sampler, RandomSampler)
    for _ in range(2):
        assert [(x.tolist(), y.tolist()) for x, y in train] == [
            (x.tolist(), y.tolist()) for x, y in other_train
        ]

    validation_batches = [(x.tolist(), y.tolist()) for x, y in validation]
    assert validation_batches == [(x.tolist(), y.tolist()) for x, y in other_validation]
    assert [len(inputs) for inputs, _ in validation_batches] == [3, 1]
    _, validation_documents = split_documents(
        documents, validation_ratio=config.validation_ratio, seed=config.seed
    )
    expected_dataset = NextTokenDataset(validation_documents, config.context_length)
    assert [
        (inputs, targets)
        for input_batch, target_batch in validation_batches
        for inputs, targets in zip(input_batch, target_batch, strict=True)
    ] == [(x.tolist(), y.tolist()) for x, y in expected_dataset]


@pytest.mark.parametrize(
    "name, value, error",
    [
        ("context_length", 0, ValueError),
        ("context_length", 2.5, TypeError),
        ("batch_size", 0, ValueError),
        ("batch_size", True, TypeError),
        ("validation_ratio", -0.1, ValueError),
        ("validation_ratio", 0.0, ValueError),
        ("validation_ratio", 1.0, ValueError),
        ("validation_ratio", float("nan"), ValueError),
        ("validation_ratio", "0.1", TypeError),
        ("seed", -1, ValueError),
        ("seed", 2**64, ValueError),
        ("num_workers", -1, ValueError),
    ],
)
def test_invalid_data_config(name: str, value: object, error: type[Exception]) -> None:
    settings = {"context_length": 2, name: value}
    with pytest.raises(error, match=name):
        DataConfig(**settings)


def test_standalone_data_apis_validate_inputs() -> None:
    with pytest.raises(ValueError, match="context_length"):
        NextTokenDataset(["abc"], context_length=0)
    with pytest.raises(TypeError, match="ordered sequence"):
        NextTokenDataset("abc", context_length=1)
    with pytest.raises(TypeError, match="document at index 1"):
        split_documents(["abc", 123], validation_ratio=0.5, seed=0)
    with pytest.raises(ValueError, match="validation_ratio"):
        split_documents(["abc", "def"], validation_ratio=1.0, seed=0)


@pytest.mark.parametrize("documents", [[], [""], ["abc"]])
def test_dataset_rejects_insufficient_tokens(documents: list[str]) -> None:
    with pytest.raises(ValueError, match="requires at least 5 tokens"):
        NextTokenDataset(documents, context_length=4)


@pytest.mark.parametrize("documents", [[], ["abc"], ["abc", "abc"]])
def test_split_rejects_insufficient_distinct_documents(documents: list[str]) -> None:
    with pytest.raises(ValueError, match="at least two distinct documents"):
        split_documents(documents, validation_ratio=0.5, seed=0)


def test_loaders_reject_split_with_insufficient_tokens() -> None:
    config = DataConfig(context_length=3, validation_ratio=0.5)
    with pytest.raises(ValueError, match="one complete window"):
        create_dataloaders(["abc", "d"], config)


def test_loader_batch_works_with_transformer() -> None:
    config = DataConfig(context_length=3, batch_size=2, validation_ratio=0.5)
    train, _ = create_dataloaders(["abc", "def", "ghi", "jkl"], config)
    model_config = TransformerConfig(
        vocab_size=ByteTokenizer.vocab_size,
        context_length=config.context_length,
        n_layers=1,
        d_model=8,
        n_heads=2,
    )

    input_ids, targets = next(iter(train))
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        model = Transformer(model_config)
        logits, loss = model(input_ids, targets)

    assert logits.shape == (2, 3, 257)
    assert loss is not None and torch.isfinite(loss)
    torch.testing.assert_close(loss, F.cross_entropy(logits.transpose(1, 2), targets))
