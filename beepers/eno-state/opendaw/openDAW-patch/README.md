# openDAW integration — Eno State ZX

Runs the beepers `device-eno-state` as a playable instrument inside the openDAW web DAW.

**Status:** device loads, UI renders, no console errors. Audio checks: see [SMOKE-TEST.md](SMOKE-TEST.md).

## Why this folder exists

`_tools/openDAW` is gitignored. Every change we make inside it would be lost on re-clone.
This folder is the **source of truth** for those changes.

| Path | Purpose |
|------|---------|
| `overlay/` | New files, mirrored at their openDAW paths |
| `modified.patch` | Edits to existing openDAW files (`git diff`) |
| `apply.sh` | Copy overlay + apply patch into openDAW |
| `build.sh` | Forge, adapters, engine, device build |
| `start.sh [--debug]` | Dev server; `--debug` opens Chrome on :9222 |
| `SMOKE-TEST.md` | Pass/fail checklist |

The device itself lives one level up: `../src/lib.rs` (Rust), built by `../../build-opendaw.sh`.

## Quick start (fresh machine)

Prereqs: nvm with Node 23, Rust nightly + `wasm32-unknown-unknown` + `rust-src`, binaryen, wabt.

```bash
cd _tools/openDAW && nvm use 23 && npm install && npm run cert   # once
cd -
./apply.sh
./build.sh
./start.sh --debug
```

Then run [SMOKE-TEST.md](SMOKE-TEST.md).

## What changes in openDAW

New files (`overlay/`):

| File | Role |
|------|------|
| `forge-boxes/.../EnoStateDeviceBox.ts` | Box schema: fields 10-23 (engine, duty, noise-pitch, lfo-depth, lfo-speed, mode, octave, tune, attack, decay, sustain, release, voicing, glide) |
| `adapters/.../EnoStateDeviceBoxAdapter.ts` | Wraps the 14 params for the UI; LFO Depth / Speed display as cents / Hz |
| `app/studio/src/eno-state-device-url.ts` | Wasm URL + box type |
| `app/studio/.../EnoStateDeviceEditor.tsx` + `.sass` | Device panel UI |

Edited files (`modified.patch`):

| File | Change |
|------|--------|
| `forge-boxes/.../devices/index.ts` | Register box in `DeviceDefinitions` |
| `adapters/src/BoxAdapters.ts` | `visitEnoStateDeviceBox` |
| `adapters/src/factories/InstrumentFactories.ts` / `InstrumentBox.ts` | Catalog entry + union type |
| `app/studio/src/boot.ts` | `extraDevices` entry |
| `app/studio/.../DeviceEditorFactory.tsx` | `visitEnoStateDeviceBox` |
| `crates/studio-boxes/src/registry.rs` | Engine-side schema for the box (keep in step with the box schema, or the engine rejects the new fields) |

Field keys 10-23 must match the `bind_parameter` calls in `../src/lib.rs`.

## Gotchas (learned the hard way)

- **PIC build.** The device must be a PIC side-module with a `dylink.0` section. Flags are in `../../build-opendaw.sh`; they mirror openDAW's `core-wasm/build-wasm.sh`.
- **wasm-opt needs feature flags** (bulk-memory, simd, sign-ext, ...) or it rejects the module.
- **Node 23** is needed for forge and the monorepo, not just the dev server.
- **Forge command** is `npx turbo run build --filter=@opendaw/studio-forge-boxes`.
- **Param types matter.** `engine` is `int32`; the other four are `float32`. Float params arrive as `Float`/`Unit`; `abi::int_value()` **panics** on them (shows as `unreachable`). Use `unit_value` then map.
- **Rebuild the engine** after any `registry.rs` change, *then* the device. `build-wasm.sh` does not overwrite `device_eno_state.wasm`.
- **Clear the Vite cache** (`node_modules/.vite`) after adapter or schema rebuilds.
- **Pitch floor.** Z80 period is a `u8`, so below ~284 Hz notes clamp to one pitch. Default **Mode = In tune** uses a float oscillator; **Z80 exact** keeps the authentic period engines.
- **Never `Tone2chEngine::new(period, 1)` for single-channel tone.** The 1-tick second channel aliases and swamps the note (every pitch sounds the same). Use `tone_1ch::ToneEngine`.
- **Box field 15 (`mode`)** must exist in the schema, `registry.rs` and `bind_parameter` or the engine panics.
- **Cross-origin isolation** headers (COOP/COEP) are handled by Vite.

## Regenerating `modified.patch`

After editing tracked files inside openDAW:

```bash
cd _tools/openDAW && git diff > ../../projects/beepers/eno-state/opendaw/openDAW-patch/modified.patch
```

New files: copy them into `overlay/` at the same relative path.

## Build history

| Phase | What | Done |
|-------|------|------|
| 1 | PIC wasm build | yes |
| 2 | Box schema + forge | yes |
| 3 | Device URL + `extraDevices` | yes |
| 3b | Adapter, visitor, factory | yes |
| 3c | Editor UI + param-type panic fix | yes |
| 4 | Build and run | yes |
| 5 | Audio verification | see SMOKE-TEST.md |
