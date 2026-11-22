# ReproCore

## Development data pipeline

`ByteTokenizer` encodes UTF-8 bytes as IDs 0–255 and reserves ID 256 for
end of document (EOD), for a vocabulary of 257. `encode(text, add_eod=True)`
appends that token. Pass `skip_special_tokens=True` to `decode` to omit EOD
tokens. Decoding validates IDs and uses strict UTF-8, so a window that cuts
through a multibyte character may raise `UnicodeDecodeError`. The tokenizer
works locally and is intended for debugging.

`create_dataloaders` takes an ordered sequence of text documents. It assigns
train and validation membership before tokenizing. The validation count is the
floor of the fraction of distinct texts, with a minimum of one. Identical
texts stay together, so the fraction of document occurrences may differ from
the requested ratio. Each split preserves the documents' original relative
order and builds its own stream with EOD after every document, including empty
documents.

Each example covers `context_length` adjacent next-token transitions. Windows
advance by `context_length` tokens, so the last target of one window is the
first input of the next. Windows can span document boundaries through EOD.
The dataset drops trailing transitions that cannot fill a window and raises if
either split is too short for one window.

```python
from reprocore.data import ByteTokenizer, DataConfig, create_dataloaders
from reprocore.models.transformer import Transformer, TransformerConfig

documents = ["First example.", "Second example.", "Third example."]
config = DataConfig(context_length=4, batch_size=2, validation_ratio=0.33, seed=7)
train_loader, validation_loader = create_dataloaders(documents, config)
model = Transformer(
    TransformerConfig(
        vocab_size=ByteTokenizer.vocab_size, context_length=config.context_length
    )
)
input_ids, targets = next(iter(train_loader))
logits, loss = model(input_ids, targets)
```

The loaders return CPU `torch.long` tensors shaped `[batch, context_length]`.
The dataset already shifts targets by one token. Both loaders keep a smaller
final batch when needed and default to zero worker processes.

Fresh loaders reproduce split membership and batch order for identical ordered
documents, settings, runtime versions, and iteration patterns. Training uses
its own seeded PyTorch generator, which advances between iterations.
Validation always follows dataset order. Python or PyTorch version changes may
change split membership or training shuffle order, respectively. These
guarantees cover data order only.
