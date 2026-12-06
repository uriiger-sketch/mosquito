# Real recordings used to validate and train the detector

None of this audio is committed to the repository. `tools/real/fetch.sh` clones
the exact versions below; every result in `docs/REAL_DATA.md` was produced from them.

| Source | What it contains | Licence | Version |
|---|---|---|---|
| **HumBug project, University of Oxford — [MozzBNN](https://github.com/HumBug-Mosquito/MozzBNN)** (Kiskin et al.; the CDC recordings were made for the Abuzz study, Mukundarajan et al. 2017, *eLife* 6:e27854) | 8 kHz phone recordings: CDC insect-culture *Ae. aegypti* (17.7 min), *Ae. albopictus* (16.6 min), *Cx. quinquefasciatus* (18.6 min), speech segments labelled; Ifakara Health Institute (Tanzania) field recordings (11.5 min); DR Congo field recordings (12.6 min); non-mosquito backgrounds: bus stop (30 min), construction site (30 min), indoor speech (6 min) | MIT (repository) | `8a808ea` |
| **HumBugDB — [Kiskin et al., NeurIPS 2021 Datasets & Benchmarks](https://github.com/HumBug-Mosquito/HumBugDB)** | Metadata of 9,295 recordings (33.5 h; species, sex, device, country). Its audio is on Zenodo (record 4904800), which was not reachable from the build environment. | MIT (code/metadata), CC-BY-4.0 (data) | `5065675` |
| **ESC-50 — [Piczak, ACM MM 2015](https://github.com/karolpiczak/ESC-50)** | 2,000 labelled 5-s real recordings, 50 everyday sound classes (snoring, breathing, fans, rain, insects, speech-like sounds, household appliances …). Used ONLY as a held-out false-alarm test. | CC BY-NC 3.0 (non-commercial; used for evaluation only, never redistributed) | `33c8ce9` |

| **HumBug — [MFCC_features](https://github.com/HumBug-Mosquito/MFCC_features)** (`mfcc_weak - Culex`) | 57 Culex phone recordings (8 kHz, 49.9 min) with 5,824 human 1-s mosquito-presence labels (HumBug Zooniverse). **Held-out test only** (`tools/real/labelled.js`). | none stated (HumBug project, Oxford) — evaluation only, not redistributed | `152a1e0` |
| **HumBug — [classification-platform](https://github.com/HumBug-Mosquito/classification-platform)** | `lib/storage/anoph_arabien.wav` (An. arabiensis, 30.7 s, 44.1 kHz/24-bit) and presence / no-presence test clips | none stated — evaluation only, not redistributed | `4e043c1` |
| **FarmSense / E. Keogh, UC Riverside** (shared by email for testing; not redistributable; further data under NDA) | Optical wingbeat-sensor transits of lab *An. gambiae*: 511 non-empty ♀ clips (unit 330019, 2023-08-14/15) and 332 ♂ clips (unit 330018, 2023-09-30 – 10-02), 44.1 kHz stereo 16-bit, ≈ 35–180 ms, with firmware `log.txt` (per-clip wbf); temperature sensor failed on both units. **Identifier test only** (`tools/real/farmsense.js`, `docs/FARMSENSE.md`). | not redistributable — evaluation only, never committed | `keogh_female.zip` sha256 `f2187e5b9e0d7872e1fb3230583d077a748634224674e3776fd1a8934b9d99db`; `keogh_male.zip` sha256 `cbcfb34d8ae894304abea375b6fc3d751a63034eaf1ba87fdbe3f169e200ede9` |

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
