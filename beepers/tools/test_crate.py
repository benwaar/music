#!/usr/bin/env python3
"""test_crate.py — verify eno-state-zx crate from crates.io builds and runs.

Creates a Rust project in _tools/crate-test, adds eno-state-zx,
builds it, renders Blue Danube to WAV, and opens it.

Usage:
    python3 -I tools/test_crate.py [version]

Default: latest version on crates.io.
"""

import shutil
import subprocess
import sys
from pathlib import Path

VERSION = sys.argv[1] if len(sys.argv) > 1 else None


def run(cmd, cwd=None):
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        sys.exit(1)
    return result.stdout


def main():
    test_dir = Path(__file__).resolve().parent.parent / "_tools" / "crate-test"

    print("==> Testing eno-state-zx from crates.io")
    print(f"    dir: {test_dir}")

    if test_dir.exists():
        shutil.rmtree(test_dir)
    test_dir.mkdir(parents=True)

    run("cargo init --name crate-test", cwd=test_dir)

    dep = f"eno-state-zx@{VERSION}" if VERSION else "eno-state-zx"
    run(f"cargo add {dep}", cwd=test_dir)

    main_rs = test_dir / "src" / "main.rs"
    main_rs.write_text("""\
use eno_state_zx::tone_1ch::ToneEngine;
use eno_state_zx::tone_2ch::{Tone2chEngine, D_MAJOR_SCALE_2CH, BLUE_DANUBE};
use eno_state_zx::wav;
use std::path::PathBuf;

fn main() {
    // 1ch engine
    let mut engine = ToneEngine::new(86);
    let sample = engine.sample(44100);
    assert!(sample == 1.0 || sample == -1.0 || sample == 0.0,
        "1ch: unexpected sample {sample}");
    println!("1ch engine: OK (sample={sample})");

    // 2ch engine
    let mut engine2 = Tone2chEngine::new(86, 87);
    let sample2 = engine2.sample(44100);
    assert!(sample2 == 1.0 || sample2 == -1.0,
        "2ch: unexpected sample {sample2}");
    println!("2ch engine: OK (sample={sample2})");

    // Frequency formula
    let freq = ToneEngine::freq_for_period(86);
    assert!(freq > 100.0 && freq < 2000.0,
        "freq_for_period(86) = {freq}, expected a reasonable audio frequency");
    println!("freq_for_period(86): {freq:.1} Hz");

    // Render Blue Danube to WAV
    let samples = Tone2chEngine::render_note_table(&BLUE_DANUBE, 44100);
    let out = PathBuf::from("blue_danube.wav");
    wav::write_wav(&out, &samples, 44100).expect("write WAV");
    println!("wrote: blue_danube.wav ({:.1}s, {} samples)",
        samples.len() as f64 / 44100.0, samples.len());

    println!("PASS");
}
""")

    print("==> Building...")
    run("cargo build", cwd=test_dir)

    print("==> Running...")
    output = run("cargo run --quiet", cwd=test_dir)
    print(output)

    if "PASS" not in output:
        print("==> FAIL: unexpected output")
        sys.exit(1)

    wav_src = test_dir / "blue_danube.wav"
    if wav_src.exists():
        print(f"==> WAV at {wav_src}")
        subprocess.run(["open", str(wav_src)])

    print("==> crates.io crate works.")


if __name__ == "__main__":
    main()
