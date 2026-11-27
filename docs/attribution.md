# Attribution and redistribution

**OWNER APPROVAL REQUIRED.** The repository has no project `LICENSE` or
`NOTICE`, project license field or project SPDX headers. Record the owner's
explicit approval of the terms and scope before publication. Repository
visibility is a separate decision.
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

The pinned dataset card metadata lists CC BY-SA 3.0 and GFDL. Its licensing
section names CC BY-SA 4.0. The applicable version, GFDL version and conditions
for redistribution of the exact corpus remain unresolved. Obtain a rights
review before proposing redistribution of that material. The local candidate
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

## License options for owner review

These examples describe choices for the project's own material. The full
texts govern their respective terms. Dataset and checkpoint rights require
separate review.

| Option | Consideration |
| --- | --- |
| MIT | Permissive reuse with preservation of the copyright and permission notices. [License text](https://opensource.org/license/mit) |
| Apache 2.0 | Permissive reuse with an express patent grant, conditions for changes and retention of applicable notices. [License text](https://www.apache.org/licenses/LICENSE-2.0) |
| GPL version 3 | Copyleft terms for conveying covered works, including source availability obligations. [License text](https://opensource.org/license/gpl-3.0) |

## Owner decisions before publication

All decisions below are **OWNER APPROVAL REQUIRED**.

- [ ] Confirm ownership and contributor permissions for code, configs,
  documentation, figures and derived evidence. Decide the terms for future
  contributions.
- [ ] Approve the project license, copyright notices and scope. Identify any
  separate terms and required attributions. Apply the approved terms to the
  repository and distribution metadata before rebuilding.
- [ ] Approve the dataset citation and attribution wording. Confirm the scope
  excludes corpus redistribution, or resolve the upstream licensing conflict
  and applicable obligations before authorizing any broader scope.
- [ ] Approve the proposed exclusion of historical checkpoints, basis bundles
  and raw research records, or establish redistribution rights and explicit
  scope for any proposed inclusion.
- [ ] Approve the exact public evidence scope, including the derived tables,
  figures, reports and provenance that would accompany the source.
- [ ] Approve the package version, release name and any release date. The
  current metadata is `0.1.0`. Research-engineering v1 names the milestone.
- [ ] Choose the intended Git remote and GitHub repository visibility, and
  decide whether to authorize an official GitHub release and tag.
- [ ] Separately decide whether to publish to a package index, and specify
  the destination and approved artifacts if so.
