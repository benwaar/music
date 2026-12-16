# Eno State ZX in openDAW — smoke test

Run after any change to the device, box schema, adapter, editor or engine.
Time: ~3 minutes. Start: `./start.sh --debug`.

## Automated pre-checks

| # | Check | Command | Expect |
|---|-------|---------|--------|
| A1 | Device unit tests | `cd ../ && cargo test` | 34 passed (incl. pitch tracking, octave, tune, ADSR, gain, Duty Z80 pitch, 64 voices, mono/glide) |
| A2 | Device wasm has `dylink.0` | `./build.sh` (prints check) | `dylink.0 present` |
| A3 | Studio type-check | `cd $OPENDAW/packages/app/studio && npx tsc --noEmit` | no output |
| A4 | Dev server up | `curl -sk https://localhost:8080 -o /dev/null -w '%{http_code}'` | `200` |

## UI checks (https://localhost:8080)

Open DevTools console first. **Pass = zero red errors throughout.**

| # | Step | Expect |
|---|------|--------|
| U1 | New Project, dismiss tour | Empty timeline |
| U2 | Add instrument, pick **Eno State ZX**, OK | Track appears, no "Audio-Engine Error" dialog |
| U3 | Device panel | Left to right: Presets (Lead, Bass, Hat), Engine (4 radio buttons), Mode (2 radio buttons), Duty, Noise, LFO, Pitch (Octave, Tune), Voice (Poly/Mono radio, Glide), Envelope (Attack, Decay, Sustain, Release). Defaults Tone, In tune, 50%, 10%, 20%, 40%, 0 oct, 0 ct, Poly, 0.00 s glide, 0.003 s, 0.100 s, 100%, 0.010 s. Duty, Noise and LFO are greyed unless the engine uses them. Hover a button for a tooltip |
| U4 | Click the on-screen keyboard or play MIDI | Beeper tone is audible |
| U5 | Click **Engine** buttons Duty, Noise, Vibrato in turn | Timbre changes each time; the matching param column un-greys (Duty, Noise, LFO) |
| U6 | Drag **Duty** while holding a note | Tone character changes |
| U7 | Drag **LFO Depth / Speed** on Vibrato | Vibrato audibly changes |
| U8 | Hold 3+ notes | All sound (polyphony) |
| U9 | Reload the page, reopen project | Params and device restored |

## Hearing it without ears (cdp-audio-tap)

Uses `tools/cdp-audio-tap` (see its README). Needs Chrome DevTools MCP or CDP.

1. Reload with `tools/cdp-audio-tap/early-patch.js` as `initScript` (must be before page scripts).
2. Do U1-U2, then add a note: double-click the piano-roll grid (snaps to a 1/16 note, ~125 ms).
3. Inject `tools/cdp-audio-tap/inject.js` (`evaluate_script`, `format: "script"`).
4. `_audioTap.clear()`, press Space, wait ~1.5 s, then `_audioTap.summary()`.

| # | Check | Expect |
|---|-------|--------|
| S1 | `_audioTap.taps()` | `1` or more |
| S2 | `summary().avgRms` / first entries | rms > 0.05 while note plays, then 0 |
| S3 | Hold preview keys 12, 24, 36, 48 and read median `peakFreq` | Roughly doubles per 12 keys (In tune mode: 120, 240, 480, 960 Hz) |
| S4 | Repeat after changing Engine | rms still > 0, peak/zero-crossing values change |

Tip: a piano-roll note is only ~125 ms (2 analysis windows). For a sustained tone, open **Add instrument**, select Eno State ZX, and hold a key on the preview piano (`svg.DevicePiano* rect[data-key=N]`, dispatch `pointerdown`, wait, `pointerup`). That played 14 windows at rms ~0.2.

Do not trust absolute pitch from the tap: the DFT has 10 Hz bins and the engine output is a 1-bit square wave (autocorrelation locks onto harmonics). Use it to prove sound exists and changes, not to tune.

## Driving the UI from automation (Chrome DevTools MCP)

- **Synthetic events do not work** for parameter values or transport buttons. Use real MCP clicks.
- **Engine and Mode are radio buttons** now: click `.engine-select label` / `.mode-select label` (synthetic `.click()` via `evaluate_script` works). Drag-values (Duty, LFO...) still need a real double-click, `Meta+a`, type, `Enter`.
- **Playback loop per engine:** double-click Stop (`LabelText` uid after Record/Play), set engine, press `Space`; if `_audioTap.summary()` says `no data`, press `Space` again (first press can hit the focused Stop button). `_audioTap.start()` is needed after inject.
- **Preview-piano `rect[data-key]` synthetic events no longer produce audio** in the Add Instrument dialog; use a piano-roll note instead.
- **Transport:** save a verbose snapshot (`take_snapshot` with `filePath`, `verbose: true`) and grep the `LabelText` uids. In the header the order is record, play, stop, loop. Click stop twice to rewind.
- A UID only stays valid until that element re-renders: after an Engine change, re-snapshot to get the new value UID.
- Piano-roll notes: dispatching pointer events on the grid canvas and a `dblclick` does create a note (default snap makes it ~125 ms).

## Engine results (G3 note, In tune mode, audio-tap)

| Engine | rms | peak Hz | peak mag | Reading |
|--------|-----|---------|----------|---------|
| Tone | 0.079 | 360 | ~95-110 | Clean tone (zero-crossing 355 agrees) |
| Duty | 0.044-0.079 | 360 | 35-95 | Pitched, duty-shaped |
| Noise | 0.034 | 70 / 50 | ~16 | No stable pitch, noise-like |
| Vibrato | 0.071-0.079 | 360 | 78-87 | Pitched; zero-crossing varies 301-366 (vibrato) |

## Known limitations

| Item | Detail |
|------|--------|
| **Z80 exact mode floor** | Period is a `u8` (1..255), like the Z80. Notes below ~284 Hz share one pitch. This is authentic; use **Mode: In tune** (default) for a full range. |
| **Plugin (VST/CLAP) not updated** | `../../plugin` still uses its own period formula and `Tone2chEngine` with the same alias risk. Port the In tune mode there next. |
| **Vibrato in In tune mode** | Depth/speed are approximations, not Z80-exact. The panel shows them in cents (0..52 ct) and Hz (0.02..10 Hz). |
| **Glide in Z80 exact mode** | Glide is smooth only in In tune mode. In Z80 exact mode a legato note jumps to the new pitch (the engines are fixed-period). |

## Known failure signatures

| Symptom | Cause | Fix |
|---------|-------|-----|
| `Could not find factory for EnoStateDeviceBox` | Adapter / visitor missing | `./apply.sh` then `./build.sh` |
| `No MidiEffectDeviceEditor found` | Editor not registered | `./apply.sh` |
| Audio-Engine Error: `unreachable` | Device panic (e.g. `int_value` on a float param) or stale engine | Check param types in `opendaw/src/lib.rs`; `./build.sh` |
| Device silent, no error | Stale device wasm | `./build.sh`, hard reload |
| Old behaviour after rebuild | Vite cache | `rm -rf $OPENDAW/node_modules/.vite`, restart |

## Result log

| Date | Tester | Result | Notes |
|------|--------|--------|-------|
| 2026-12-11 | Claude (CDP) | A1-A4 pass; U1-U3 pass, 0 console errors; S1-S2 pass (rms 0.157, peak 110 Hz) | Sustained preview-key hold: 14 windows, rms ~0.2. Pitch not verified (see Known limitations: low notes clamp). U5-U9 not run. |
| 2026-12-11 | Claude (CDP) | U5, U6, U8 pass; U7 weak pass; Z80 toggle pass; U9 not verified | U5 engines differ (Tone/Duty/Noise/Vibrato). U6 Duty 50% rms 0.079 vs 15% 0.066. U7 only 2 windows per run (~125 ms note), inconclusive. U8 three notes rms ~0.10-0.13 vs 0.079 single. Z80 exact: notes set to MIDI 48 (~130 Hz) played at ~B3/C4 (~250-260 Hz) = period clamp, as documented. U9: reload returned to dashboard with "No projects yet" because the scratch project was never saved; rerun after saving the project. |
| 2026-12-11 | Claude (CDP) | Phase UX panel: U3 pass (layout, radio selectors, grey-out), U5 pass; 0 console errors | Engine/Mode are radio groups. Grey-out class toggles per engine (Tone: all 3 greyed; Duty, Noise, Vibrato: only own column active). Mode radio toggles both ways. Audio-tap, G3-ish note F3 in piano roll: Tone rms 0.091, Duty 0.097, Noise 0.032 (scattered pitch), Vibrato 0.086. First layout wrapped "In tune" onto 2 lines; fixed with nowrap and min-width. U9 still not run. |
| 2026-12-11 | Claude (CDP) | Presets and icon: pass, 0 console errors | Lead = Duty 25%, Bass = Tone 50%, Hat = Noise pitch 90% (Mode greys on Noise). Icon is the stock Square symbol on track and device header; after changing `InstrumentFactories.ts` run `turbo build --filter=@opendaw/studio-adapters` or the old icon stays. Sound of presets not measured. |
| 2026-12-11 | Claude (CDP) | U9 pass | Set Lead preset + Z80 exact, Save as u9-test (openDAW menu > Save), navigated to the dashboard, opened the project from the list: Engine Duty, Mode Z80 exact, Duty 25%, grey-out correct. Plain reload of an unsaved project still returns to an empty dashboard (expected). |
| 2026-12-11 | Claude (CDP) | R1 octave/tune/ADSR/gain: pass, 0 console errors | A1: 24 passed. Voice gain 0.20 -> 0.12: summed window rms 0.272 -> 0.164 (ratio 0.60). Octave +1: D#4 -> D#5 (zero-crossing 635 Hz). Attack 0.5 s: 125 ms note rms 0.081-0.094 -> 0.007-0.018. Level vs Vaporisateur default (first window): Eno 0.094 sustained, Vaporisateur 0.061 decaying. Browser caches the device wasm: after `build.sh`, hard reload (`navigate_page` type reload, ignoreCache). Decay, Sustain, Release, Tune checked by unit tests only, not in the browser. |
| 2026-12-11 | Claude (CDP) | R2 voices/Duty/vibrato units/mono: UI pass, 0 console errors | Duty engine in Z80 mode was ~16% flat (0.835x): it used the Tone 24 T formula while the Duty engine counts 57 T loops; now inverts the real cycle (80 + 57 x (hi+lo)). Audio-tap D#4 Duty Z80: 320/310 Hz (want 311). Voices 16 -> 64 (unit test, 40 held notes). LFO Depth/Speed now read ct/Hz (10 ct, 4.02 Hz at defaults). Voice column: Poly/Mono radio toggles and Glide shows. Mono glide audio checked by unit tests only (two overlapping piano-roll notes not driven in the browser). |
