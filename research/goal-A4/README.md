# A4 speech replay

A4 uses two separately pinned VoxCPM2 cohorts. The saved Sleepy RAW64 uses core `52102e88` and ParticleGAN 0.10.1. The current training feasibility probe uses the product's core `b1f780de` and ParticleGAN 0.11.1. Each command writes into a new directory and uses the recorded execution owner for model work. `A4_VOX_ARCHIVE` is the original private VoxCPM2 experiment root containing the frozen teacher cache, RAWs, native workers, WAVs and observer receipts.

## Reproduce the historical results

```sh
python research/goal-A4/parse_run.py --archive "$A4_VOX_ARCHIVE"
python research/goal-A4/parse_run.py --archive "$A4_VOX_ARCHIVE" --second-seed
```

The first command checks the four-utterance shifted/constant/late comparison at training seed 7. The second checks two earlier utterances at unit strength on independently trained seed 11723. Their utterances and strength settings differ.

## Replay the panel

The registered sentences, voice-design prompts, seeds, thresholds and train/held-out assignments are in [panel.json](panels/panel.json). The realized four reference hashes are in [realized-speakers.json](panels/realized-speakers.json).

```sh
python research/goal-A4/run_arm.py --archive "$A4_VOX_ARCHIVE" --arm s0-vox-controls \
  --seed 7 --gpu 1 --out "$A4_RUNS/controls"

python research/goal-A4/run_arm.py --archive "$A4_VOX_ARCHIVE" --arm s0-vox-voices \
  --seed 7 --gpu 1 --cuda-construction --out "$A4_RUNS/voices"
```

The construction variant applies the admitted GPU as the default device only while opening the registered inference session. It runs the original generation code in its normal context. It must reproduce four known OFF PCM streams byte for byte before it synthesizes the reference voices. A new attempt can reuse sealed case results with `--resume-from PRIOR_RUN` after the original owner reaps its worker.

## Score native WAVs

```sh
python research/goal-A4/observe.py whisper --archive "$A4_VOX_ARCHIVE" \
  --run "$A4_RUNS/voices" --gpu 1 --out "$A4_RUNS/asr"
python research/goal-A4/observe.py wavlm --archive "$A4_VOX_ARCHIVE" \
  --run "$A4_RUNS/voices" --gpu 1 --model-dir "$A4_WAVLM" --out "$A4_RUNS/sv"
python research/goal-A4/score/analyze.py \
  --panel "$A4_VOX_ARCHIVE/scheduled-strength-sleepy-raw64-confirmation-20261121.fxxixmvj" \
  --observer "$A4_RUNS/asr" --embeddings "$A4_RUNS/sv"
```

The Whisper execution uses its original, qualified GPU environment and reads the existing first observations for the archive. WavLM Base Plus SV uses revision `feb593a6c23c1cc3d9510425c29b0a14d2b07b1e`. The first A4 execution used Torch 2.14.1+cu130, Transformers 4.57.6 and Accelerate 1.16.0. Existing authenticated vectors can be supplied through `--reuse-speaker PREVIOUS_RUN PUBLIC_RECEIPT`. The 16-pair calibration uses the two development reference voices only. Report missing measurements explicitly when a clip falls outside an observer's qualification.

[Central research card and receipts](https://github.com/HyperGAN/particle-sliders/pull/417)
