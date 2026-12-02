# Prism — Understanding Latent Spaces by Building One

## The thing LLMs already do

Give a multimodal LLM an image of a sunset over the ocean. Ask it to write music to accompany it. It can do this — not because someone hand-coded "sunset = slow major chords", but because the model has learned an internal representation where visual warmth, musical warmth, and the word "warm" all live near each other.

That internal representation is a **latent space**. It's the core mechanism behind cross-modal AI — translation between images, text, audio, video. Every time an LLM takes one kind of input and produces a different kind of output, it's routing through a shared latent space where meaning is encoded as geometry.

This is powerful. It's also opaque. You can use it without understanding how it works.

Prism is about understanding how it works — by building one from scratch.

## What we're building

A small neural network (a VAE — Variational Autoencoder) that compresses melodies into a 32-dimensional latent space. That's it. No text, no images, no transformer — just melodies in, compressed representation in the middle, melodies out.

But that compressed representation is the same *kind* of thing that sits inside a multimodal LLM. By building it small and inspectable, we can:

- **See** the latent space — plot it, colour it by mood or energy, watch clusters form
- **Walk through it** — interpolate between a bright flowing melody and a dark angular one, hear the transition
- **Sample from it** — pick random points, decode them, listen to what comes out
- **Measure it** — how much information survives the compression? Do similar melodies actually land near each other?

None of that is possible with a production LLM. The latent space of GPT-4 has billions of dimensions and you can't inspect it. Ours has 32 and we can plot every one.

> **Deep dive:** See [phase2-vae.md](phase2-vae.md) for the VAE architecture and [phase2-latent-space.md](phase2-latent-space.md) for visualisation and interpolation.

## Chromesthesia: the intuition

[Chromesthesia](https://en.wikipedia.org/wiki/Chromesthesia) is a form of synaesthesia where hearing sound triggers the perception of colour. A chromesthete hears a C major chord and sees warm gold. A minor seventh might appear as deep blue-violet.

This isn't random. The associations are consistent across people — bright, high-energy music maps to warm saturated colours; slow, dark music maps to cool desaturated tones. The brain has a shared representation between auditory and visual processing, and the cross-modal connection happens at that abstract level, not at the level of raw frequencies and wavelengths.

That's exactly what a latent space is. The VAE doesn't store "C4 = this number". It learns that bright, flowing melodies have qualities that cluster together — and those qualities are the kind of thing you could map to colour, motion, texture.

Chromesthesia is what makes latent spaces intuitive: **the brain already does this. We're learning how the maths version works.**

Later, once the latent space is validated, we can build a cross-modal head that maps melody latent vectors to visual parameters — hue, saturation, brightness, motion, texture. Artificial chromesthesia, using our own model. But that's exploration built on understanding, not the starting point.

## What we proved: melody in, colour out

We built the cross-modal head. An MLP sits on top of the frozen VAE encoder and maps 32-dim latent vectors to five visual parameters: hue, saturation, brightness, motion, texture. The pipeline is end-to-end: feed in a melody JSON, get back a colour field painting.

![Melody → Rothko colour fields](../_data/plots/demo_rothko.png)

Each melody produces a Rothko-style composition. Brightness is the strongest learned signal — high-register melodies (ABBA) produce lighter paintings, low-register pieces (Beethoven) produce darker ones. Motion controls the band structure: flowing melodies get more bands with uneven proportions. Texture controls edge softness.

![Mood vs predicted hue](../_data/plots/cross_modal_mood_vs_hue.png)

The correlation between mood labels and predicted hue is directionally correct but weak — bright melodies trend warmer than melancholic ones. This is the proxy target bottleneck: two-class labels ("bright" or "melancholic") don't give the network enough signal. Brightness works well (r=0.71) because it's derived from actual note data, not coarse text.

> **Deep dive:** See [phase5-cross-modal-learning.md](phase5-cross-modal-learning.md) for the cross-modal concept, [phase5-proxy-targets.md](phase5-proxy-targets.md) for how we derived training targets without ground truth, and [phase5-frozen-encoder.md](phase5-frozen-encoder.md) for the transfer learning pattern.

## Where this goes: personalised chromesthesia

Real chromesthesia is personal. One person hears a minor chord and sees deep blue. Another sees grey-purple. Both are consistent, both are valid — there's no "correct" colour for a sound.

The system should work the same way:

1. **Calibration** — play a melody, show several Rothko palette variants. The user picks the one that "feels right". Repeat for a handful of songs. Now we have *their* colour-emotion mapping.
2. **Adapted model** — fine-tune the cross-modal head on their choices, or learn a per-user transform on the visual params. Their palette, not a generic one.
3. **Reverse direction** — the user paints a Rothko (or picks one). Extract the colours, proportions, edge softness → visual params → inverse head → latent vector → VAE decoder → melody. The melody reflects *their* interpretation of that image.

This is the full loop: music → colour → music, mediated by a shared latent space, personalised to how *you* experience the connection. That's what makes it more than a demo — it's a tool for exploring your own cross-modal perception.

> **Deep dive:** See [phase1-tensor-encoding.md](phase1-tensor-encoding.md) for how melodies become numbers, [phase2-gru.md](phase2-gru.md) for the sequential encoder, and [phase2-data-augmentation.md](phase2-data-augmentation.md) for expanding the training corpus.

## What the latent space tells us

The key property: **similar melodies land near each other.** Not similar notes — similar *feel*. Two melodies can use completely different pitches, rhythms, and tempos but both feel flowing and melancholic. If the VAE learns well, they sit near each other in the latent space despite their surface differences.

That's the same thing happening inside a multimodal LLM when it connects a sunset image to gentle music. The model doesn't match pixels to frequencies. It matches the *qualities* of one to the *qualities* of the other, through a shared representation where "warm", "calm", and "golden" are neighbours regardless of modality.

By building a small latent space and inspecting it, we learn:
- How neural networks compress sequential data (melodies are sequences of notes)
- What the KL divergence term does (regularises the space so interpolation works)
- Why similar inputs cluster (the loss function rewards it)
- How generation works (sample a point, decode it — the space between training examples is meaningful)
- Why reconstruction isn't perfect (compression is lossy — the model keeps what matters, drops what doesn't)

These are the same principles at work in every foundation model. We just get to see them.

> **Deep dive:** See [phase1-schemas.md](phase1-schemas.md) for the data validation layer and [phase1-dataset.md](phase1-dataset.md) for the PyTorch Dataset interface.

## For the presentation

**One-liner:** LLMs already translate between images and music via latent spaces — Prism is about understanding how, by building a small one we can actually see.

**Three-sentence pitch:** Multimodal AI maps between images, text, and audio through internal latent representations. We built a small VAE on melody data to make that mechanism visible — we can plot the latent space, walk through it, sample from it, and measure what the network learned. Chromesthesia (sound→colour synaesthesia) is the human intuition for the same idea, and later we'll explore it with our own model.

**Slide structure:**

1. *"LLMs already do this"* — give an LLM an image, it makes music. How? Latent spaces. Shared internal representations where meaning is geometry.
2. *"What is a latent space?"* — chromesthesia as the intuition. The brain already has a shared representation between hearing and seeing. We're learning how the maths version works.
3. *"We built one"* — 956 real melodies compressed to 32 dimensions. Show the t-SNE plot — bright melodies cluster separately from dark ones. The network learned to organise by feel, not by notes.
4. *"We can walk through it"* — interpolation between a bright flowing melody and a dark angular one. Play the audio. Smooth transition, no collapse.
5. *"We can generate from it"* — sample random points, decode them. Generated melodies score above the corpus average on music theory validation (0.698 vs 0.656).
6. *"Artificial chromesthesia"* — a cross-modal head maps melody latent vectors to colour, motion, texture. Show the Rothko paintings — each melody produces a unique colour field composition.
7. *"Personal, not generic"* — real chromesthesia is personal. The system should be too. Calibrate to the user's colour-sound mapping, then run it both ways: melody → painting, and painting → melody. The full loop, personalised.
8. *"Why this matters"* — same technique applies to any cross-modal problem. Finance: shared embeddings between text reports and numerical positions. Healthcare: clinical notes and lab results. Accessibility: adapting to how individual users perceive cross-modal connections. The pattern is universal.

**Key visuals:**
- t-SNE plot coloured by mood (bright/melancholic) — [`_data/plots/latent_by_mood.png`](../_data/plots/latent_by_mood.png)
- t-SNE by energy — [`_data/plots/latent_by_energy.png`](../_data/plots/latent_by_energy.png)
- Rothko colour field paintings — [`_data/plots/demo_rothko.png`](../_data/plots/demo_rothko.png)
- Mood vs predicted hue scatter — [`_data/plots/cross_modal_mood_vs_hue.png`](../_data/plots/cross_modal_mood_vs_hue.png)
- Colour swatches per melody — [`_data/plots/cross_modal_swatches.png`](../_data/plots/cross_modal_swatches.png)
- The pipeline diagram: melody → encoder → 32d latent → decoder → melody → cross-modal head → Rothko painting

**Numbers to cite:**
- 956 real melodies, augmented to 3,824
- 32-dimensional latent space
- 5–7 visible clusters in t-SNE
- Interpolation smoothness: minimum 0.927 cosine similarity across all pairs
- Generated melody quality: 0.698 avg vs 0.656 corpus avg
- Training: loss 766 → 364 over 50 epochs
- Cross-modal: brightness correlation r=0.71, hue directionally correct
- 5 visual dimensions: hue, saturation, brightness, motion, texture

> Full concept: [prism-vision.md](prism-vision.md) · Deep dives: [phase2-vae.md](phase2-vae.md), [phase2-latent-space.md](phase2-latent-space.md), [phase4-generative-eval.md](phase4-generative-eval.md), [phase5-cross-modal-learning.md](phase5-cross-modal-learning.md)
