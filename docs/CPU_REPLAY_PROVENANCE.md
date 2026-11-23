# Provenance, authorship and sharing scope

Verified on 9 November 2026 for version 0.1.0. The synthetic replay, third-party
dataset, article material and historical experiment results have distinct origins.

## Synthetic replay and CPU comparison

`industrial_replay.core.synthetic_sample` generates the demonstration entirely
from the included sine functions and seeded uniform noise. It creates 720
scheduled slots, 714 finite readings, one manually specified +9 °C interval,
and six explicit missing readings. Parameters were selected for this software
fixture; none were estimated from external records. Timestamps, units, event
and gap are fictional. No AGV telemetry, weather records or mission plans enter
the fixture. Event labels are passed only to the offline evaluator.

The sample under `examples/cpu_replay/` and all nine configurations under
`examples/cpu_model_comparison/` come from this same generator. Every fitted
model and global scaler uses synthetic training data only. There are no reused
real-boiler checkpoints or fitted real-data parameters. Models retain the
architectures/backend families of the historical project; the CPU adapter and
evaluation protocol are new work.

Project author: João Jesus. The historical work originated in a time-series
analysis course. The replay, CPU integration, tests, release documentation and
provenance checks were developed with OpenAI Codex assistance in November 2026.
This attribution does not transfer authorship of upstream data, paper content,
or scientific libraries to the project author. Dependencies retain their own
licences and notices.

## Code licensing update: 23 November 2026

The original project source code and accompanying project-authored
documentation are now explicitly licensed under the [MIT License](../LICENSE)
by João Jesus. This grant is separate from the dataset and article licences;
it does not relicense third-party materials or older copies of them in Git
history. See [licence scope and third-party notices](../THIRD_PARTY_NOTICES.md).
The data verification and experiment evidence dated 9 November above are
unchanged by this licensing update.

## Historical boiler dataset: CC0, independently verified

Source: Cao, Hu, Jiang, Chen, Zheng and Shang,
[*A long-tailed distribution time-series dataset in boiler equipment*, Figshare,
version 1](https://doi.org/10.6084/m9.figshare.28868849.v1).
The [official Figshare API record](https://api.figshare.com/v2/articles/28868849)
identifies the dataset licence as
[CC0](https://creativecommons.org/publicdomain/zero/1.0/).
This was retrieved directly on 9 November 2026; the article's licence was not
used to infer the dataset licence.

Both published ZIPs were downloaded and their CSV contents compared with the
repository's committed Git blobs. Each match is byte-for-byte, with 86,400
data rows and 31 columns. File names were changed in the repository:

| Repository file | Original Figshare ZIP member | SHA256 of CSV bytes |
| --- | --- | --- |
| `data/chinese_boiler_dataset/data.csv` | `xinan_uncompleted_data.csv` | `195b5e6e9b1b7c01613eb00f1f684e61aa237938239454dd7a00d86dd9cfdab0` |
| `data/chinese_boiler_dataset/data_AutoReg.csv` | `xinan_completed_data.csv` | `e4c6078775fc24a72e3c1be4bb36c36902a2d6c30c1358bcba409caadf072f84` |

Windows checkout settings may convert LF to CRLF. The hashes above refer to
the canonical committed bytes, not such a converted working copy.
[PROVENANCE.json](../data/chinese_boiler_dataset/PROVENANCE.json) records the
versioned DOI, source URLs, licence metadata, ZIP/member hashes, comparisons
and historical derived-file hashes.

`derived/boiler_repaired.csv` is the same committed data as `data_AutoReg.csv`.
The other `derived/subset_*.csv` files are historical column-selection and
granularity artifacts produced by the project's preprocessing work. Their
source is the boiler dataset; they are not fictional replay records. Their
hashes are recorded without claiming a rerun of the complete historical grids.

For this release, `columns.csv` is an identifier index generated from the raw
dataset header, preserving the old reference-table schema. Human-readable
physical meanings are referenced via Table 1 of the paper. This replaces the
older transcribed article descriptions in the current tree.

## Article and figure: a different licence

Associated paper: Hu et al. (2025),
[*A long-tailed distribution time-series dataset in boiler equipment*,
Scientific Data 12, 742](https://doi.org/10.1038/s41597-025-05096-4).
The [article copyright notice](https://pmc.ncbi.nlm.nih.gov/articles/PMC12052967/)
states [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
This designation is separate from the dataset's CC0 metadata.

The copied paper Figure 3,
`data/chinese_boiler_dataset/41597_2025_5096_Fig3_HTML.png`, has been removed
from the current release tree. Refer to the article for the original image.
The earlier figure and glossary descriptions remain in historical Git commits
under their original provenance. Git history has not been rewritten. Neither
the dataset's CC0 label nor the new fictional sample relicenses those older
article materials.

## Reproduction boundary

The standalone replay needs only Python 3.12 and no packages. The optional
model comparison has a separate CPU environment whose requirements are pinned.
This release validates a fresh package installation and clean source checkout;
see [RELEASE_VALIDATION.md](RELEASE_VALIDATION.md).

Committed boiler outputs are historical experiment artifacts, not newly
validated results. New replay examples demonstrate a causal software pipeline
on one constructed episode. They do not establish physical failure detection,
future-risk probabilities, or real-world commercial performance. Access to a
repository or its history does not itself change these per-material rights.
