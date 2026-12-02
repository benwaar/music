# CycleGAN Domain Translation — Findings

## Setup

- **Task:** Unpaired domain translation between SID (C64) and MOD (Amiga/tracker) spectrograms
- **Dataset:** 18,271 4-second mel-spectrogram segments (128 bins, 128 frames)
- **Architecture:** CycleGAN with two generators (G_AB: SID→MOD, G_BA: MOD→SID) and two PatchGAN discriminators
- **Training:** 40 epochs on Mac M3 MPS, ~20 mins/epoch, ~25 hours total overnight
- **Reconstruction:** Griffin-Lim vocoder from generated spectrograms

## Spectrogram observations

**SID → MOD (epoch 40):**
- Melodic contour and rhythm structure preserved well
- Low-frequency energy redistribution — SID's sharp bass band widens toward MOD's broader low-end
- High-frequency content slightly more diffuse, consistent with MOD's sample-based timbre
- Most structural learning happened in the first 15 epochs; epochs 15–40 refined texture

**MOD → SID (epoch 40):**
- Structure preserved, timbral shift in the expected direction
- Translated output gains SID's characteristic bright, narrow bass band
- Sharper harmonic lines in the mid-range

**Progression (epochs 15 → 25 → 40):**
- Diminishing visual returns after epoch 15–20
- Later epochs refine spectral texture rather than adding structural changes
- No signs of mode collapse or training instability

## Listening impressions

- Melody and rhythm clearly preserved in both directions
- Timbral shift subtle but audible — expected, since SID and MOD are both chiptune (close domains)
- SID→MOD: less buzzy, slightly more rounded/full
- MOD→SID: tighter bass, sharper attack
- Griffin-Lim artifacts (metallic phasing) present on all outputs — normal for spectrogram-based reconstruction, not a GAN issue

## What worked

- CycleGAN successfully learns chip-type-specific spectral characteristics without paired data
- Cycle consistency loss keeps translations grounded — no hallucinated structure
- 40 epochs sufficient; diminishing returns after ~20

## Limitations

- Domain gap between SID and MOD is small (both chiptune), so transformations are subtle
- Griffin-Lim reconstruction adds its own artifacts, making it hard to isolate GAN quality
- No pix2pix comparison — would need paired data (same track rendered through both emulators)

## Comparison with pix2pix (not trained)

pix2pix architecture was built but requires paired SID/MOD spectrograms of the same musical content. No shared stems were found in the download sets. CycleGAN's unpaired approach was the right choice for this data.

## Next

- Phase 3: Conditional generation (cGAN with chip-type or style labels)
- A neural vocoder (e.g. HiFi-GAN) would remove Griffin-Lim artifacts and give a cleaner evaluation signal
