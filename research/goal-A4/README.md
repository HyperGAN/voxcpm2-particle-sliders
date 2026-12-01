# A4 speech replay

A4 uses two separately pinned VoxCPM2 cohorts. The saved Sleepy RAW64 uses core `52102e88` and ParticleGAN 0.10.1. The current 64-update training runs use the product's core `b1f780de` and ParticleGAN 0.11.1. Model jobs use the recorded execution owner and write each new attempt to a separate directory. `A4_VOX_ARCHIVE` is the original private VoxCPM2 experiment root containing the frozen teacher cache, RAWs, native workers, WAVs and observer receipts.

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

## Current training quarters

Sleepy seed 1 retains its original current-pin resource-probe cohort name. Continue from its saved FULL1 with the original cache and optimizer state. Each update records a durable claim and FULL checkpoint. Updates 16, 32, 48 and 64 also export RAW. Each lease ends before the next training, rendering or observation job. A qualified failure stops that seed.

```sh
python research/goal-A4/train.py --origin "$A4_ORIGIN" --lineage "$A4_LINEAGE" \
  --target 16 --out "$A4_RUNS/q16-train"
python research/goal-A4/evaluate_current.py --origin "$A4_ORIGIN" --lineage "$A4_LINEAGE" \
  --archive "$A4_VOX_ARCHIVE" --voices "$A4_VOICES" --step 16 --phase check --out "$A4_RUNS/q16-check"
python research/goal-A4/observe.py whisper --archive "$A4_VOX_ARCHIVE" \
  --run "$A4_RUNS/q16-check" --gpu 1 --out "$A4_RUNS/q16-whisper"
python research/goal-A4/quarter_gate.py --lineage "$A4_LINEAGE" --step 16 \
  --render "$A4_RUNS/q16-check" --observer "$A4_RUNS/q16-whisper"
python research/goal-A4/parse_quarter.py --origin "$A4_ORIGIN" --lineage "$A4_LINEAGE" --step 16 \
  --render "$A4_RUNS/q16-check" --observer "$A4_RUNS/q16-whisper"
```

`A4_ORIGIN` contains the completed first update, `A4_LINEAGE` holds the seed's durable update records, and `A4_VOICES` contains the frozen voice descriptors. Repeat the sequence for each subsequent quarter with fresh output directories. The quarter parser verifies the exact exported tensors against FULL, actual GPU and host peaks, resolved gains, all four native WAVs and their independent integrity observations. It reports matched WER and pacing whenever the observations qualify.

At update 64 select `--phase development` on the completed RAW. Pass the resulting native run to both observers and supply the central `native-s0-vox-development-score-s7.json` receipt to `score/analyze.py --calibration-receipt` to use the frozen speaker line. Pass one `--cohort RENDER SCORED_JSON` for each independent training seed to `score/development.py`.


## Recalculate the published development results

Set `A4_RECEIPTS` to the central checkout's `docs/research/receipts/A4` directory. This command reads the published per-case results and hashes and runs without the private models or waveforms.

```sh
python research/goal-A4/score/qualification.py --receipts "$A4_RECEIPTS" --concept sleepy --seeds 1 2
```

Append seed 3 after its native receipts are available. Use `--concept whispered` for the separately trained delivery treatment. The output gives each seed's matched candidate gain against the shifted baseline, OFF variation, and means on the shared zero/half/full cases. The sample standard deviation and adoption margin require all three baseline seeds.

[Central research card and receipts](https://github.com/HyperGAN/particle-sliders/pull/417)
