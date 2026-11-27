# Attribution and redistribution

**LICENSE DECISION REQUIRED.** The repository has no project `LICENSE` or
`NOTICE`, no project license field, and no project SPDX headers.
The owner must explicitly approve terms before a conventional open-source
release. Public GitHub visibility by itself grants no general reuse rights.
[GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)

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

The pinned dataset card metadata lists CC BY-SA 3.0 and GFDL, while
its licensing section names CC BY-SA 4.0. The applicable version, GFDL
version and conditions for redistribution of the exact corpus or
snapshots are **NOT VERIFIED**. The checked-in CSVs and plots report
derived study measurements. The owner should confirm rights for the
proposed evidence release and keep corpus shards, article text,
basis bundles and model checkpoints out of it unless their respective
redistribution rights are verified.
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

- [ ] Confirm ownership and contributor permissions for code, configs,
  documentation, figures and derived evidence.
- [ ] Approve an explicit license and scope for each category and identify
  any material governed by separate terms.
- [ ] Confirm the rights and attribution for any proposed external data or
  assets. Treat checkpoint and dataset redistribution as separate decisions.
- [ ] Record required notices and carry the approved terms into repository
  files and package metadata. Review the exact release contents and retain
  any notices required by their terms.
