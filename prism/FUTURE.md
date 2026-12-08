# Future Work

# Explore personal Chromoatic Mapping

- **Chromesthesia loop** — personalised colour-sound mapping, inverse cross-modal head (image → melody), calibration UI.


## Cross-Modal Refinements (Sarno-informed)

Review lessons learned and apply research-backed improvements to the cross-modal mapping. Derived from Sarno (2006), Hubbard (1996), and our own PoC findings.

| Improvement | Source | Effort | Impact | Description |
|---|---|---|---|---|
| Interval direction → brightness | Hubbard 1996 | Low | High | Ascending intervals = lighter, descending = darker. Richer than average octave |
| Split texture → attack + sustain | Sarno (ballistic vs sustained) | Low | Medium | Short staccato = high attack; long legato = high sustain. 6 visual params instead of 5 |
| Interval variance → band contrast | Hubbard 1996 | Low | Medium | Leapy melodies get dramatic colour jumps between bands; stepwise get subtle shifts |
| Gravity as vertical position | Sarno (gravity) | Medium | High | Heavy melodies → mass at bottom of Rothko; light melodies float to the top |
| Note density → saturation | Sarno (volume = saturation) | Medium | High | Many notes per bar = loud = high saturation. Fixes the flat saturation problem |
| Hupka cross-cultural baselines | Hupka et al. 1997 | Research | High | Better-grounded default palette before personalisation. Cross-cultural colour-emotion data |
| Emotion4MIDI labels | — | Medium | High | Replace coarse two-class auto-labels with probability distributions. Better supervision |
| Larger corpus (17k) | — | Low | Medium | Lakh GitHub mirror has 17k files, we use 1k. More data, more variety |

See [docs/inspiration/rothko.md](docs/inspiration/rothko.md) for full analysis of Sarno's cross-modal framework and how it maps to our model.

---

## Cross-Modal Applications

The latent-space cross-modal technique is domain-agnostic. Any two modalities that share meaning but differ in surface form are a candidate.

### Finance

**Trade flow sequences → sentiment embeddings.**
Encode trade sequences into a latent vector, map to market mood space. Cluster by regime (risk-on, risk-off, panic). Interpolate between regimes to stress-test portfolios.

**Fund factsheets (text) ↔ holdings data (numerical).**
Shared latent space where a fund's description and its actual positions live near each other. Spot inconsistencies — a fund that says conservative but holds like growth.

### Accessibility

**Text → tactile patterns for visually impaired users.**
Encode text sentiment, map to vibration patterns (intensity, rhythm, texture). Same architecture: encoder → latent → cross-modal head → haptic output.

**Sign language video → speech prosody.**
The feel of how someone signs (sharp/flowing/emphatic) maps to intonation in synthesised speech.

### Healthcare

**Clinical notes (text) ↔ vital signs (time series).**
When notes say "stable" but vitals cluster with deteriorating patients — early warning.

### Creative Tools

**Architecture → soundscape.**
Encode floor plans, map to ambient audio. What does this room sound like?

**Recipes → flavour profiles.**
Encode ingredient sequences, map to taste dimensions. Interpolate between cuisines.

### Education / Neurodivergence

**Learning style adaptation.**
Same concept encoded in multiple modalities. Users who struggle with one get it routed through their preferred modality via the shared latent space.

---

The core pattern: two domains that share meaning but have different surface forms. Encode both, learn the bridge.
