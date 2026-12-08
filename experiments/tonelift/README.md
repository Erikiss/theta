# tonelift: adapting a tonal ASR model through Theta's latent space

Does a weight change that Theta's decoder can express adapt a Fongbe ASR model
to tones better than a plain weight change of the same tensors?

The experiment takes a working CTC model, picks a few tensors at its top, and
adapts them to speakers the model has never heard, three ways:

| arm | what Adam updates |
|---|---|
| `weights` | the tensors themselves |
| `lora` | a low-rank update of the tensors |
| `theta` | Theta's latents `z`, with weights `W(z) = W0 + D(z) - D(z0)` |

`D` is the frozen Theta decoder and `z0` the latents of the original weights
`W0`. The subtraction makes the run start exactly at the working model
(`W(z0) = W0`), whatever the decoder's reconstruction error is; this is the
recipe of [`notebooks/train.ipynb`](../../notebooks/train.ipynb), extended to
several windows and to a subset of a larger model
([`anchored.py`](anchored.py)).

All arms see the same batches in the same order for the same number of steps.
Each arm's learning rate and stopping step are chosen on dev speakers, and the
table is computed on a third, disjoint set of test speakers.

## What is measured

Scores ([`tone.py`](tone.py)), all on NFD-normalized text:

- **SER tonal**: syllable error rate with tone marks, the headline number.
- **SER toneless**: the same after removing tone marks, so segmental errors only.
- **tone error**: among syllables whose segments were recognized, the share
  with wrong tone marks. This isolates tone from everything else.

Checks and controls:

- **start check**: largest difference between `W(z0)` and `W0`, and between
  their logits. Must be at rounding level.
- **`theta_reconstruction`**: the model with `D(z0)` in place of `W0`, which
  shows what the anchoring avoids.
- **`control_random_weights`**, **`control_shuffled_theta`**,
  **`control_random_latent`**: changes with the same resulting weight-change
  norm as the Theta result but no learned content: Gaussian noise per tensor,
  the Theta change with its entries permuted, and a random latent step whose
  size is searched until the decoded change has that norm. Equal latent steps
  are amplified very differently by the decoder, so controls are matched on the
  weight change, not on the latent step.
- **differences**: 95% bootstrap intervals over test speakers.
- **geometry**: norm and effective rank of each arm's change, and the overlap
  of the top singular subspaces of the Theta change with the other arms'
  (as projector overlaps, which stay defined when singular values are close).

## Run

```bash
pip install wsl-theta soundfile
huggingface-cli download JaimeMaLangue/JML-fon-speech-v1 transcribed.csv audio_transcribed_000.tar \
    --repo-type dataset --local-dir data/jml
(cd data/jml && tar -xf audio_transcribed_000.tar)

python -m experiments.tonelift.run --manifest data/jml/transcribed.csv --out artifacts/tonelift
```

The manifest is a CSV with `audio_path`, `transcription`, `speaker_id` and
`duration`; audio is 16 kHz mono. `--model` takes any `Wav2Vec2ForCTC`
checkpoint with a stable-layer-norm encoder, `--select` the regexes of the
tensors to adapt, `--theta` the Theta checkpoint. The model below the lowest
adapted layer is run once and its outputs cached, so every training step only
replays the top; with a GPU, raise `--steps` and the split sizes.

`results.json` holds everything above; `delta-<arm>.safetensors` is each arm's
weight change. To bake one into the model and time it on a single CPU thread:

```bash
python -m experiments.tonelift.export --delta artifacts/tonelift/delta-theta.safetensors \
    --save artifacts/tonelift/model --manifest data/jml/transcribed.csv
```

Theta is only used to find the change. The exported model has the baseline's
tensors and runs without it.

## Memory

`AnchoredLatent.weights()` builds the graph through the decoder for all windows
at once. `leaf_weights()` and `pull_back()` do the same step in two passes:
the task loss is differentiated to the weights first, then that gradient is
pulled through the decoder one batch of windows at a time, so memory stays
that of one batch however many tensors are adapted.

## First results

One CPU run each, one seed, on a stand-in for a competition setup: the public
[`Professor/mms-300m-fongbe`](https://huggingface.co/Professor/mms-300m-fongbe)
model, the first audio archive of the public
[JML Fongbe corpus](https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1)
and `theta-200M`. 600 training utterances from 88 speakers, 150 dev
utterances from 22, 300 test utterances from 32, no speaker shared. The
baseline was trained on another corpus and writes almost no tones on this one
(tone error 47%), so the adaptation mostly has to teach the top of the model
to write tones.

### Head: `lm_head` and the final layer norm (77,898 weights, 305 Theta tokens)

400 steps of 8 utterances. Learning rates tried: `weights` 1e-4 to 0.1,
`lora` 1e-3 to 0.1, `theta` 1e-3 to 0.3; each arm's best on dev lies inside
its range. Test speakers, percent:

| arm | SER tonal | SER toneless | tone error | CER | ‖ΔW‖ |
|---|---:|---:|---:|---:|---:|
| baseline | 64.07 | 29.55 | 47.46 | 29.28 | 0 |
| `weights` (lr 0.01) | **45.76** | 28.59 | **23.29** | 22.90 | 47.5 |
| `lora` (rank 8, lr 0.01) | 47.21 | 28.86 | 25.29 | 23.70 | 32.7 |
| `theta` (lr 0.1) | 48.16 | 28.78 | 26.66 | 24.29 | 23.9 |
| `theta_reconstruction` | 64.00 | 29.98 | 47.49 | 29.55 | 8.5 |
| `control_random_weights` | 64.19 | 30.17 | 47.46 | 29.89 | 23.9 |
| `control_shuffled_theta` | 64.85 | 30.42 | 47.55 | 29.70 | 23.9 |

- **The Theta change carries real tone information.** It cuts the tone error
  from 47.5% to 26.7% on unseen speakers (95% interval of the difference
  −22.8 to −18.7 points) and leaves the toneless SER where it was. Changes of
  the same norm without learned content do nothing to the tone error.
- **It does not beat plain fine-tuning of the same tensors.** `theta` minus
  `weights`: +1.6 to +3.2 points SER tonal, +2.3 to +4.5 points tone error.
  The best `lora` run is about one point ahead of it as well (47.2 against
  48.2; the two come from separate runs, so there is no interval).
- **It is not faster either.** At every evaluation step the best `weights`
  run is ahead of the best `theta` run (dev SER tonal after 50 steps: 52.2
  against 57.8), and a step through the decoder took about 1.1 s against
  0.4 s here.
- **The start is exact, the reconstruction is not.** `W(z0)` differs from
  `W0` by 7e-9 and its logits by 2e-6. `D(z0)` alone is 26% to 172% away from
  these tensors in relative norm. That the reconstructed head still scores
  like the baseline says these tensors tolerate that error; it is not
  evidence that Theta reproduced them.
- **Where the changes live.** The top-8 output (class) subspace of Theta's
  change to `lm_head.weight` overlaps the fine-tuning change by 0.54 (chance
  0.11), its input subspace by 0.15 (chance 0.008): the two find related
  output directions and mostly different input directions. Theta's change has
  the higher effective rank (64 against 49).
- `control_random_latent` could not be matched in norm: on the shell a fully
  random latent decodes to a change of norm 14.6, less than the trained
  change, and destroys the model (SER above 100%). The trained latents moved
  the weights further than a random latent does while keeping the model
  working.
