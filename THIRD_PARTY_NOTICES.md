# Licence scope and third-party notices

## Original project code and documentation

The original source code and accompanying project-authored documentation by
João Jesus are licensed under the [MIT License](LICENSE), added on
23 November 2026. This includes the original code in `python_scripts/`,
`industrial_replay/` and `tests/`. This grant covers the project author's rights
only; it does not claim ownership of, or relicense, third-party materials.

The following materials have separate provenance and terms. A repository-level
MIT licence does not replace their licences or notices.

## Boiler dataset: CC0

The historical boiler data originate from Cao, Hu, Jiang, Chen, Zheng and Shang,
*A long-tailed distribution time-series dataset in boiler equipment*,
[Figshare, version 1](https://doi.org/10.6084/m9.figshare.28868849.v1).
The source metadata identifies the dataset as
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).

This applies to the source records in `data/chinese_boiler_dataset/data.csv`
and `data_AutoReg.csv`. Historical data transformations in the same directory
are identified separately in
[PROVENANCE.json](data/chinese_boiler_dataset/PROVENANCE.json).
The dataset is not presented as the project author's original telemetry and
is not relicensed under MIT. The provenance record also distinguishes the
fictional, locally generated replay sample from these external records.

## Associated article: CC BY-NC-ND 4.0

The associated Hu et al. article in *Scientific Data*,
[DOI 10.1038/s41597-025-05096-4](https://doi.org/10.1038/s41597-025-05096-4),
is licensed separately under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

The article's copied Figure 3 and transcribed glossary material were removed
or replaced in the current release. Copies in older Git revisions retain their
original provenance and restrictions. They are excluded from the MIT grant.
Adding this licence does not rewrite or relicense the repository's history.
See [CPU_REPLAY_PROVENANCE.md](docs/CPU_REPLAY_PROVENANCE.md).

## Software dependencies

External libraries imported or installed through the requirements files retain
their respective licences, copyright notices and attribution requirements.
They are not relicensed under the project's MIT License. The dependency
environment is separate from the original project source code.
