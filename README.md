# RWKV4Anki

RWKV4Anki brings recurrent spaced-repetition inference to Anki Desktop. It uses
[RWKV-SRS](https://github.com/zaguk/rwkv-srs) to maintain a compact recurrent
state for your review history, predict the probability that you will remember
cards, and update those predictions as you study.

The add-on bundles RWKV-SRS’s Rust/PyO3 backend and its thin Python facade. It
does not depend on Torch. Prediction and state building support optimized CPU
modes and optional GPU acceleration on compatible hardware.

## Attribution and AI authorship

RWKV4Anki and RWKV-SRS originated from the
[RWKV implementation](https://github.com/open-spaced-repetition/srs-benchmark/tree/main/rwkv)
in the Open Spaced Repetition
[`srs-benchmark`](https://github.com/open-spaced-repetition/srs-benchmark)
project, authored by [1DWalker](https://github.com/1DWalker). We gratefully
acknowledge that work as the foundation of this project.

v3o’s interleaved streams, which let each of RWKV’s memory streams build on what
the others have found, come from [Expertium](https://github.com/Expertium)’s
[`rwkv-anki-autoresearch`](https://github.com/Expertium/rwkv-anki-autoresearch)
project, which [introduced this
design](https://github.com/Expertium/rwkv-anki-autoresearch/commit/6b03026e495317750990f9cda9455c2f73b2bd39).
Thank you to Expertium for this work.

**AI-authorship disclaimer:** This entire RWKV4Anki project—including its Anki
integration, user interface, checkpoint orchestration, tests, tooling,
documentation, and subsequent development—was coded by AI under human
direction: by OpenAI’s Codex through release v0.1.2, and by Anthropic’s Claude
since then. RWKV-SRS carries the same disclosure for its adaptation, Rust
implementation, Python bindings, tests, and tooling. This statement does not
supersede the attribution above for the original RWKV source on which these
projects were based.

Third-party attributions and exact locked dependency license texts for the
native runtime are included in packaged releases and recorded in RWKV-SRS’s
[`THIRD_PARTY_NOTICES.md`](https://github.com/zaguk/rwkv-srs/blob/main/THIRD_PARTY_NOTICES.md)
and
[`THIRD_PARTY_LICENSES.txt`](https://github.com/zaguk/rwkv-srs/blob/main/THIRD_PARTY_LICENSES.txt).

> **Pre-1.0 software:** RWKV-SRS’s API and checkpoint format may still change.
> RWKV4Anki pins an exact runtime version, but retaining normal backups while
> using pre-release software is recommended.

## Introduction to RWKV

[RWKV](https://github.com/BlinkDL/RWKV-LM) is a neural-network architecture that
combines useful properties of recurrent neural networks and Transformers. Like
an RNN, it can carry information forward in a compact recurrent state instead
of repeatedly rereading the complete history.

The Open Spaced Repetition benchmark adapted RWKV to review histories from the
Anki10k dataset. The model processes reviews in chronological order and can use
context shared across a collection, including cards, sibling notes, decks,
presets, answer time, and recent performance. Unlike algorithms that optimize a
separate parameter set for each user, the benchmark trained one shared model on
5,000 users and evaluated it on different users, repeating the split for full
coverage.

The v1 model and state provide two useful kinds of prediction; v2o and v3o
support Immediate predictions only:

- **RWKV Immediate (RWKV-P)** estimates recall immediately before a review.
  Because it incorporates the latest answers from across the collection, it is
  most useful when predictions are refreshed while you study.
- **RWKV Forgetting Curve** estimates how recall changes with elapsed time. It
  supports more traditional predict-ahead reports and scheduling experiments.

In the benchmark’s published
[results without same-day reviews](https://github.com/open-spaced-repetition/srs-benchmark#without-same-day-reviews),
RWKV-P leads every practical spaced-repetition algorithm shown. It has the best
Log Loss, RMSE(bins), and AUC among schedulers; the table’s one lower
RMSE(bins) entry is explicitly a metric exploit with no practical scheduling
use. RWKV-P also leads the published table that includes same-day reviews.
Benchmark results describe aggregate predictive accuracy and do not guarantee
the same margin for every individual collection.

## Add-on features

- **RWKV Live Session:** refreshes predictions between reviews and selects
  cards whose estimated recall is below your desired retention.
- **Immediate and Forgetting Curve tools:** inspect Card Info, calculate average
  retrievability, and generate filtered decks from RWKV predictions.
- **Evaluation and calibration:** compare predictions with actual review
  outcomes using Log Loss, RMSE(bins), AUC, calibration graphs, and Live Session
  history.
- **CPU and GPU support:** choose optimized CPU modes or compatible GPU modes
  for prediction and large state builds. The setup wizard can benchmark the
  available choices on your collection.
- **Partial state loading:** study operations such as Live Session load only
  the relevant card, note, deck, and preset state from the complete checkpoint
  when possible, then release that in-memory state when the operation ends.
  This reduces RAM usage compared with keeping the entire collection state
  loaded while studying.
- **Local checkpoints:** preserve RWKV’s recurrent collection state so it does
  not need to be rebuilt whenever Anki starts.

Supported model generations are v3o (Immediate), v2o (Immediate) and v1 (Immediate
and curves). v1 is the original
model described above; the “o” marks generations trained for this project. New
installations start on v3o, and an existing installation keeps the generation it
was using. Choose a generation in **Settings → Advanced → RWKV State Settings → RWKV
Generation**; each generation keeps its own checkpoint. Forgetting-curve
features and Behavior Lab are available with v1.

v3o is more accurate than v2o and v1. For a fair comparison, a version of each was
trained on 5,000 users, and all three were tested on the same reviews from 5,000
others:

| Generation | LogLoss | RMSE(bins) | AUC |
| --- | --- | --- | --- |
| **v3o** | **0.2745** | **0.0198** | **0.8385** |
| v2o | 0.2762 | 0.0206 | 0.8356 |
| v1 | 0.2789 | 0.0215 | 0.8314 |

LogLoss and RMSE(bins) measure prediction error, so lower is better. For AUC,
higher is better. v3o’s LogLoss was 0.6% lower than v2o’s and 1.6% lower than
v1’s, and v3o was better than v2o for 86% of those users. All three predicted
recall for the start of each review, and only cards that had not been deleted
were counted. These are overall results and do not guarantee the same margin for
every collection; **Compare Generations** in Advanced Settings tests the
generations on your own reviews.

**The v2o and v3o you get are better than the versions in that table.** A test
needs users that the model has never learned from, so those versions were trained
on only half of the 10,000 users in the dataset. Versions trained on 8,900 users
were tested on 983 others:

- Their LogLoss was lower than that of the 5,000-user versions: by 0.37% for v2o
  and about 0.35% for v3o.
- v3o’s LogLoss was 0.6% lower than v2o’s and 2.0% lower than v1’s, which has no
  larger version.

The tested v2o is `v2o-w1-9000e15`, which you get as v2o’s default model. The v3o
you get has learned from almost all the remaining users as well, 9,900 in all, so
it can’t be tested the same way.

v2o reads Anki’s review log, card list and deck list directly and derives its
own inputs from them. It predicts recall for the moment a review starts, which
it works out as the time Anki recorded the answer minus the answer time; v1 was
trained on the time of the answer.

v2o and v3o cannot predict a card until that card has a learning review: a card
imported together with its scheduling may have none, and is then left out of Live
Sessions until it is learned again.

v3o reads the same review log, card list and deck list as v2o and works wherever
v2o works. It also keeps a memory for each creation block: a group of up to 25
cards that were created in one sitting. Deleting a card, even one you never
studied, or adding cards with earlier creation times (for example by updating a
shared deck) can regroup cards you have already studied, and RWKV then asks
whether to rebuild its checkpoint. **Continue Anyway** keeps the checkpoint:
cards you have already studied keep their blocks until you rebuild, and
predictions may be less accurate until then. Like v2o, v3o has no forgetting
curves. **Compare Generations** tests it against the others on your own reviews.

**v3o helps most with long histories.** With both designs trained on the same
5,000 users and tested on 5,000 others, v3o was a better model than v2o for 98.6%
of the 691 users with more than 100,000 reviews, against 74% of those with up to
10,000.

The main reason is its training. v2o was trained on stretches of 8,192 reviews
and started each one with a blank memory. v3o was trained on each user’s reviews
in order and kept its memory from start to finish. The longer your history, the
more this change lowers LogLoss (prediction error):

| Your reviews so far | up to 8k | 8k–33k | 33k–100k | 100k–200k | 200k–500k | over 500k |
| --- | --- | --- | --- | --- | --- | --- |
| **LogLoss lower by** | 0.03% | 0.12% | 0.21% | 0.30% | 0.39% | 0.65% |

The gain is also largest for cards you have not seen in a long time: 1.02% for
cards last reviewed over a year ago. Calibration shows the same pattern:
RMSE(bins) was 7.2% lower overall and 18% lower for users with more than about
410,000 reviews, not counting same-day reviews.

The table and the paragraph below it are for this change alone, in the same test.
All figures count only cards that had not been deleted. The last one in the table
comes from only 65 users, so it is less certain.

A checkpoint belongs to the generation and weights that built it: after you
switch either, RWKV needs a checkpoint built for the new choice from your review
history (**RWKV → Manage Checkpoint**).

All three generations support optionally including deleted-card review history
in state building; deleted cards are never offered for study.

**v5o was removed.** A profile that used it switches to the default generation,
v3o, when it opens, and RWKV says so once; build v3o's checkpoint from
**RWKV → Manage Checkpoint**. Each profile's v5o checkpoints are deleted when the
profile opens, to free disk space.

### Model choices and precision

- **Bundled models:** one v3o weight set (`v3o-acd-sym-w1-9900`), two v2o weight
  sets (`v2o-w1-9000e15`, v2o's default, and `v2o-w1-9000`) and two v1 models.
- **FP16 card/note storage is on for new configurations.** It makes checkpoints
  about half the size and uses less RAM. Rounding can slightly change
  predictions. Existing FP16 or FP32 choices are preserved. Switching storage
  precision requires a full history rebuild.
- **GPU (Full FP16) is the default prediction mode on supported hardware.**
  Half-precision GPU math can improve throughput, with small prediction and
  near-threshold ordering differences. It is independent of storage precision;
  changing prediction math does not require rebuilding state. CPU Fast remains
  available when GPU support is unavailable. Guided Setup compares Fast with
  Full FP16 and selects the fastest successful measurement.
- **Compare before changing.** Setup's optional accuracy tuning offers
  **Compare Storage Sizes (FP16 vs FP32)**. Advanced Settings also compares
  storage precision and GPU prediction differences; General **Compare Modes**
  measures prediction throughput. Storage comparisons are disposable and never
  automatically change precision or retain a checkpoint.

Changing model generation, underlying weights, deleted-card history policy, or
storage precision requires a compatible checkpoint or a history rebuild. Simply
installing an update does not convert an existing checkpoint's precision. Keep
normal Anki backups and allow the add-on to rebuild incompatible state.

RWKV4Anki requires Anki Desktop 26.05 or newer on Windows, macOS, or Linux. The
add-on manifest records 26.09.4 as the currently tested Anki release without
blocking later versions. RWKV4Anki does not run on AnkiMobile or AnkiDroid.
Filtered decks generated on a desktop can be synced to another device, but they
cannot update RWKV predictions between reviews there and are not recommended as
the normal way to use the add-on.

## Known issues

### Expanding popup on some Windows systems

On some Windows computers, opening a dropdown or date-and-time picker in an
RWKV4Anki window can make a blank white area repeatedly grow from the popup. If
this occurs, open **RWKV → Settings → Advanced → Appearance** and enable
**Windows Display Bug Patch**, then reopen the affected RWKV window.

## How to install

1. Open this repository’s [Releases](../../releases) page.
2. Download the `.ankiaddon` file matching your operating system and CPU:

   | Computer | Release architecture |
   | --- | --- |
   | Most Windows and Linux PCs | `x86_64` |
   | Windows on ARM | `aarch64` |
   | Intel Mac | `x86_64` |
   | Apple Silicon Mac | `aarch64` |
   | ARM64 Linux | `aarch64` |

3. In Anki Desktop, open **Tools → Add-ons**, choose **Install from file…**, and
   select the downloaded file.
4. Restart Anki when prompted. RWKV4Anki’s setup wizard will help choose
   appropriate features and performance settings.

## How to package it yourself

The public source includes a standard-library Python packager. It requires
Python 3.11 or newer and produces a self-contained `.ankiaddon` in `dist/`.

From the repository root, package with the pinned official RWKV-SRS release for
the current computer:

```bash
python scripts/package_addon.py --version dev
```

The packager downloads only the exact RWKV-SRS wheel selected by
`rwkv-srs.lock.json` and verifies the release’s hashes and provenance. It also
downloads the five stable models declared by `rwkv-models.lock.json` (one v3o
weight set, two v2o weight sets and two v1 models), verifies their SHA-256
values, and includes them in their generation-specific `rwkv_srs/pretrained/v3o/`,
`rwkv_srs/pretrained/v2o/` or `rwkv_srs/pretrained/v1/` directories. Anki does
not download the runtime or models after installation.

Official GitHub Releases build each architecture on a matching native runner.
They also include `SHA256SUMS` and `RELEASE_PROVENANCE.json`, which bind every
add-on bundle to this source export, the pinned RWKV-SRS release, and the fixed
model hashes.

To package with your own complete RWKV-SRS wheel:

```bash
python scripts/package_addon.py \
  --wheel /path/to/rwkv_srs.whl \
  --version dev
```

To combine your own native extension with a matching RWKV-SRS runtime wheel:

```bash
python scripts/package_addon.py \
  --native-extension /path/to/_native.abi3.so \
  --runtime-wheel /path/to/rwkv_srs.whl \
  --version dev
```

See the [RWKV-SRS repository](https://github.com/zaguk/rwkv-srs) for building a
portable wheel or a host-optimized native binary yourself. Run
`python scripts/package_addon.py --help` for target selection, offline caching,
local model overrides, and the complete packaging interface.

## Source availability

This repository is a generated distribution mirror containing the add-on
runtime and end-user packaging tools. Development tests, benchmarks, and
internal project records remain in the private canonical repository.

No license is granted for RWKV4Anki by this repository. Third-party notices
included with packaged releases apply only to their respective components.
