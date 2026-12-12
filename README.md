# VoxCPM2 Particle Sliders

Fresh native fits use `particle-joint2-r16-v1`, the current leaderboard winner: shared-net rank-16 branches with one shared width-384 mixing net and a 256×4 bank, and the antisymmetric joint2 critic on full mono waveforms. Core 0.18.0 and ParticleGAN 0.18.0 with `unified_v20` train all native denoising DiT and base/residual LM Q/K/V/O projections against matched 48 kHz teachers. [Training, RAW and FULL](backends/voxcpm2-native/README.md#fresh-native-training)

Archived cycle28 (`anima-2b-v2`) RAWs still load through the `voxcpm2_native` backend; a FULL binds the source of every module its backend, network and critic reach, so archived FULL packets resume with the product revision that wrote them. In the preceding 0.16.2 cycle28 cohort (it predates the joint2 port), one stock update on the released VoxCPM2 checkpoint trained all 192 projections on two paired reference rows. Moving strength from 0 to +1 changed the 7,680-sample waveform by 0.00306 mean absolute amplitude. A separate native model load reproduced both waveforms bit for bit from RAW. This CPU check took 78.6 minutes and peaked at 13.98 GiB host memory. Speech quality and held-out effect transfer remain unmeasured. [Pretrained verification](docs/paired-native-waveform-smoke.json)

## Historical native waveform profile

The earlier HNDL waveform profile has a planning estimate of **60 GiB GPU / 18 GiB host** for batch 2, four frames, ten Euler steps and up to 256 prefix positions. Its matched fixed-waveform inference estimate is **10 GiB GPU**. [Historical memory ledger and limits](MEMORY.md)

The explicit [native waveform backend](backends/voxcpm2-native/README.md)
now preserves the measured full-waveform implementation, scoped fresh
initialization, RAW exports and strict FULL restores. Its
[HOW/value guide](docs/voxcpm2-native95-learning-rates.md) and
[portable values](https://github.com/HyperGAN/voxcpm2-particle-sliders/blob/ffb4e74c8f8c9fbfb4c311abb56f2adefcfc2dc5/docs/voxcpm2-native95-learning-rates.json) record the completed
G0.012/G0.001 Sleepy comparison: both score0.0 at32 updates on two equal cases.
Every OFF and ON was rated3/4; no successful Sleepy effect, unique optimum,
default or automatic-use authority is established. Saved firsts and the original
failed core remain unchanged. No adapter-weight release is verified.

The historical backend uses Particle Sliders core 0.18.0 and ParticleGAN 0.18.0
with pinned HNDL and HyperGAN. Its waveform training uses the stock Unified
v20 recipe and keeps `ema_decay=None`.
The earlier core41f packaging record and measured runtimes retain their
original identities. CUDA still requires controller-owned admission. Public
fixed-duration rendering and the earlier native EOS previews use different
execution protocols.

The original scaffold context follows unchanged.

---

# VoxCPM2 Particle Sliders — review scaffold

Public source publication is authorized; final implementation review is pending.
The complete sanitized implementation is on [review/implementation](https://github.com/HyperGAN/voxcpm2-particle-sliders/tree/review/implementation)
and will be proposed in a draft pull request. It is not merged or release-ready.

The export includes no model/adapter weights, recordings, audio, judge maps or
keys, private run evidence, or training outputs. Only the approved sanitized
source export is used; the original private checkout/history is not published.

Focused CPU budget/hardening checks passed43 cases. Historical/small-random
native modules establish software behavior only. Wide-waveform training remains
blocked; pretrained speech, character fidelity, GPU fit and native quality are
unqualified. Public GPU UUID placeholders deliberately admit no physical device;
protected-GPU, lease, process, memory and source/admission guards remain.

See [PUBLICATION.md](PUBLICATION.md) for source lineage and validation scope.
Automated CI is not configured; no hosted check pass is claimed.

### Scheduling the original eager native-EOS path

The shared activation gate can also scale a saved DiT-only RAW adapter per
acoustic patch when a calibrated direction and gate settings are available.
[Native gate setup and calibration](backends/voxcpm2-native/README.md#gate-the-saved-raw-adapter-in-native-eos-generation)

An owner already running the original cached VoxCPM2 eager waveform path can
wrap a single native generation call with `voxcpm2_native.frame_strength.eos_patch_schedule`.
Pass effective strengths in `[0,1]` and use the resulting list to record the
patches that were actually emitted. The last strength repeats through native
EOS or the original cap. This scope uses the original stop head, cached
feedback and decoder. Use the fixed-patch `frame_gains` API for the separate
fixed-length waveform path.

Three Sleepy RAW64 timing panels produced sixteen new 48 kHz waveforms
through native EOS. At nominal 0.75, using 0.80 for six patches and 0.70
for six before returning to 0.75 recovered the measured pacing loss from
constant strength. Both early-heavy outputs passed speech integrity and
matched OFF on pacing. The reversed library case lacked a comparable score.
At nominal 0.5, late-heavy showed positive pacing gain against OFF, with
the constant arm missing a comparable library score.
[Per-case evidence](docs/sleepy-raw64-native-eos-timing.json)

A follow-up kept the first six patches at 0.75 and moved the same two
six-patch changes later. For replay of the tested Sleepy RAW64 profile,
pass `[0.75] * 6 + [0.80] * 6 + [0.70] * 6 + [0.75]` to
`eos_patch_schedule`. Its mean pacing gain was +0.00024 versus −0.02025
at constant 0.75 across the two matched cases. The tram case improved.
Both scheduled waveforms passed the native speech check. The reversed
library case lacked a comparable pacing score, and its archived neutral
speech verdict remains unmeasured.

All eight waveforms in a fresh two-case panel reached native EOS. In the
window case, all three profiles passed the speech check and tied at
+0.02353 in pacing gain. The clock case fell below the 0.80 transcript
threshold in every arm, including OFF, so the full panel has no comparable
mean for that panel.

A separate four-utterance confirmation produced 16 native-EOS waveforms,
all of which passed the frozen speech check. Mean pacing gain was +0.02465
at constant 0.75, +0.03002 with shifted early emphasis and +0.02939 with
its reverse. Shifted early emphasis improved two cases over constant, tied
one and lost one. Use the shifted early profile for the tested Sleepy RAW64
setup.
[Follow-up evidence](docs/sleepy-raw64-shifted-six-native-eos.json)

On four held-out utterances, mean log active speech seconds versus OFF changed
by −0.00935 for CFP, −0.01120 for CLABS and +0.02508 for random. CFP averaged
−0.01325 against its equal-dose constant. The full-panel CLABS and random
timing contrasts remain unmeasured after the bounded searches.
[Activation-gate evidence](docs/sleepy-raw64-activation-gate-evidence.json) ·
[Exact-control searches](docs/sleepy-raw64-bounded-exact-controls.json)

The experimental S-PSR scope can use a fitted coefficient and direction to
edit the native acoustic patch conditioning directly. The standalone study
used zero RAW strength and measured the resulting pacing on four held-out
utterances. [Native S-PSR replay](backends/voxcpm2-native/README.md#replay-the-fitted-s-psr-intervention)

## Cached-prefix Sleepy RAW64 comparison

The shared live calibration reached 3/8 firings for CFP and 5/8 for CLABS,
both within one patch of the four-of-eight target. Four separate held-out
utterances used the same native reference cache within each case, the same
total steering strength on the first four patches, and zero strength in
the remaining patches through native EOS. All eight comparisons passed
independent speech integrity.

CFP averaged −0.01023 in intended pacing versus OFF and +0.02130 versus
its dose-matched constant. CLABS averaged −0.03426 versus OFF and −0.00204
versus its constant. [Per-case native and pacing evidence](docs/sleepy-raw64-cached-prefix-heldout.json)
