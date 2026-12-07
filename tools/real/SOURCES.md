# Real recordings used to validate and train the detector

None of this audio is committed to the repository. `tools/real/fetch.sh` clones
the exact versions below; every result in `docs/REAL_DATA.md` was produced from them.

| Source | What it contains | Licence | Version |
|---|---|---|---|
| **HumBug project, University of Oxford — [MozzBNN](https://github.com/HumBug-Mosquito/MozzBNN)** (Kiskin et al.; the CDC recordings were made for the Abuzz study, Mukundarajan et al. 2017, *eLife* 6:e27854) | 8 kHz phone recordings: CDC insect-culture *Ae. aegypti* (17.7 min), *Ae. albopictus* (16.6 min), *Cx. quinquefasciatus* (18.6 min), speech segments labelled; Ifakara Health Institute (Tanzania) field recordings (11.5 min); DR Congo field recordings (12.6 min); non-mosquito backgrounds: bus stop (30 min), construction site (30 min), indoor speech (6 min) | MIT (repository) | `8a808ea` |
| **HumBugDB — [Kiskin et al., NeurIPS 2021 Datasets & Benchmarks](https://github.com/HumBug-Mosquito/HumBugDB)** | Metadata of 9,295 recordings (33.5 h; species, sex, device, country). Its audio is on Zenodo (record 4904800; downloaded for Part F, row below). | MIT (code/metadata), CC-BY-4.0 (data) | `5065675` |
| **ESC-50 — [Piczak, ACM MM 2015](https://github.com/karolpiczak/ESC-50)** | 2,000 labelled 5-s real recordings, 50 everyday sound classes (snoring, breathing, fans, rain, insects, speech-like sounds, household appliances …). Used ONLY as a held-out false-alarm test. | CC BY-NC 3.0 (non-commercial; used for evaluation only, never redistributed) | `33c8ce9` |

| **HumBug — [MFCC_features](https://github.com/HumBug-Mosquito/MFCC_features)** (`mfcc_weak - Culex`) | 57 Culex phone recordings (8 kHz, 49.9 min) with 5,824 human 1-s mosquito-presence labels (HumBug Zooniverse). **Held-out test only** (`tools/real/labelled.js`). | none stated (HumBug project, Oxford) — evaluation only, not redistributed | `152a1e0` |
| **HumBug — [classification-platform](https://github.com/HumBug-Mosquito/classification-platform)** | `lib/storage/anoph_arabien.wav` (An. arabiensis, 30.7 s, 44.1 kHz/24-bit) and presence / no-presence test clips | none stated — evaluation only, not redistributed | `4e043c1` |
| **Abuzz — Mukundarajan et al. 2017, *eLife* 6:e27854** (Zenodo [4964774](https://zenodo.org/records/4964774), copy of Dryad doi:10.5061/dryad.98d7s) | The nine per-species `.rar` archives: 300 smartphone recordings (4.89 h) of lab colonies, cut into 3,517 windows of 5 s. **Identifier benchmarks only** (`tools/real/benchmark.js`, `docs/BENCHMARK.md`; `tools/real/mv-benchmark.js`, `docs/MULTIVARIATE.md`). | CC0 1.0 — evaluation only, not redistributed | Zenodo 4964774 (MD5 and SHA-256 per archive in `docs/BENCHMARK.md` §8) |
| **BioDCASE 2026 Task 5 development set** (Zenodo [19095788](https://zenodo.org/records/19095788)) | `Development_data.zip`: 271,380 clips of the nine vector species in five recording domains; a seeded, stratified subset of 6,918 clips (≤ 500 per species × domain) is scored in Part C, and of 10,908 clips (≤ 1000) in Part F. **Identifier benchmarks only.** | CC BY 4.0 — evaluation only, not redistributed | Zenodo 19095788 (checksums in `docs/BENCHMARK.md` §8) |
| **HumBugDB audio** (Zenodo [4904800](https://zenodo.org/records/4904800); Kiskin et al., NeurIPS 2021) | 4 zips, 4,055,443,016 B, downloaded 2026-12-06 with `fetch-zenodo.sh` and MD5-verified (9,295 WAV clips). Not used by Part C (`docs/BENCHMARK.md`); used by Part F (`docs/MULTIVARIATE.md`) for the nine species. Labels from HumBugDB metadata `5065675` (row above). | CC BY 4.0 — evaluation only, not redistributed | Zenodo 4904800 |
| **CD-MSC — BioDCASE 2026 Task 5 baseline** ([Yuanbo2020/CD-MSC](https://github.com/Yuanbo2020/CD-MSC)) | `framework/metadata.py`: the species and domain coding of BioDCASE file names; its reported baseline figures are quoted, not measured, in `docs/BENCHMARK.md` §2.4. | see repository | `a7b36f5` |
| **Private test data, shared by email by a research group** (not redistributable) | Optical wingbeat-sensor clips of sexed laboratory *An. gambiae*. Used ONLY to test the identifier and the short-clip f0 estimator (`tools/real/transit-f0.js`). The data, the analysis driver and its results are kept outside this repository and will be published only with the data owner's permission. | not redistributable | — |

Split discipline: no recording is ever cut in time. `tools/real/splits.js`
assigns every MozzBNN recording to a site — the three CDC culture files are
ONE site (one Alcatel 4009X phone, one day, one insectary, per the HumBugDB
`5065675` metadata), Ifakara is one site of two sessions (Tascam, then Alcatel;
cup numbers recur), and the DRC, bus-stop, construction-site and indoor-speech
files are one site each. Every choice and every reported MozzBNN number uses
whole sites: leave-one-site-out folds, or one fixed dev/test split (test =
DRC and the construction site). `tests/real-splits.test.js` checks that no
recording and no site is on both sides. The engine's burst-accumulation operating points
were chosen earlier on the first half of every MozzBNN recording, so for those
no MozzBNN number is fully held out (`docs/REAL_DATA.md`). ESC-50 and the
HumBug Culex labelled set are never used for any choice.
