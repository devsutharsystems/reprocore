# Attribution and redistribution

## Project license

The owner confirmed ownership of ReproCore's source, including Codex-generated
contributions, and approved Apache License 2.0 for ReproCore's own work.
The project declares `Apache-2.0` in its package metadata and includes the full
license in both distributions. WikiText-2 and dependencies retain their
upstream terms. [Apache License 2.0](../LICENSE)

Section 4(d) covers applicable upstream `NOTICE` attributions when distributing
a derivative of a work supplied with those notices. The source and package
review found no bundled third-party material requiring a project `NOTICE`.

## Dataset and research materials

The historical corpus is Salesforce's WikiText-2 raw variant
`wikitext-2-raw-v1`, pinned to
`b08601e04326c79dfdd32d625aee71d232d685c3` on Hugging Face. It derives
from English Wikipedia articles. Cite Stephen Merity, Caiming Xiong,
James Bradbury and Richard Socher, *Pointer Sentinel Mixture Models*
(2016), arXiv:1609.07843. The repository loader pins the shard hashes
and records the preprocessing and split handling.
[Original paper](https://arxiv.org/abs/1609.07843) ·
[Pinned shards listing](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) ·
[Loader](../reprocore/data/wikitext.py)

The pinned dataset card metadata lists CC BY-SA 3.0 and GFDL. Its licensing
section names CC BY-SA 4.0. The applicable version, GFDL version and conditions
for redistribution of the exact corpus remain unresolved. Obtain a rights
review before proposing redistribution of that material. The release scope
contains derived study measurements and excludes corpus shards, article text,
basis bundles and model checkpoints. Review evidence and checkpoint rights
separately for any future release scope.
[Pinned dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) ·
[Public evidence inventory](evidence/README.md)

## Dependencies

The wheel declares separate dependencies. These attributions reflect
the installed distributions' license files and metadata. Each dependency
distribution carries its own terms and any bundled component notices.

| Component | License evidence |
| --- | --- |
| PyTorch | BSD-style root license, with separate licenses and notices for bundled code. [Upstream notice](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| NumPy | BSD-3-Clause root license, with other terms for bundled components. [Upstream notice](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| PyYAML | MIT root license. [Upstream notice](https://github.com/yaml/pyyaml/blob/main/LICENSE) |
| PyArrow | Apache-2.0 with a distribution `NOTICE` and third-party terms. [Upstream notice](https://raw.githubusercontent.com/apache/arrow/main/LICENSE.txt) |
| Matplotlib | Matplotlib's PSF-based terms with additional bundled-code licenses. [Upstream license](https://matplotlib.org/stable/project/license.html) |
| pytest | MIT. [Upstream notice](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| Ruff | MIT for Ruff, with additional third-party notices. [Upstream notice](https://github.com/astral-sh/ruff/blob/main/LICENSE) |
| setuptools and pip | MIT for each project, with notices for separately bundled code. [setuptools notice](https://raw.githubusercontent.com/pypa/setuptools/main/LICENSE) · [pip notice](https://github.com/pypa/pip/blob/main/LICENSE.txt) |

## Owner decisions before publication

The selected plan is a public GitHub repository, `devsutharsystems/reprocore`,
with proposed tag `v0.1.0`. PyPI publication is deferred. The public source
includes reports, derived evidence and figures. Cached WikiText-2 shards,
historical checkpoints, basis bundles and original experiment archives stay
local.

The owner approved the license and release scope. GitHub publication and
tagging await a separate instruction.
