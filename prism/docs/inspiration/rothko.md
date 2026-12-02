# Mark Rothko — Cross-Modal Inspiration

Mark Rothko is one of the most compelling artists to reverse-engineer into a profile because his entire visual philosophy was explicitly designed to evoke raw human emotion, spiritual resonance, and immersive, atmospheric weight.

While Rothko resisted being labeled purely as a "synesthete" or a "color field painter," he frequently spoke about his paintings in musical terms—referring to harmonics, chords, resonance, breath, and spatial envelopment. He famously noted that he wanted viewers to experience his paintings with the same emotional intensity and temporal presence that people feel when listening to music.

---

My personal chromesthesia and Mark Rothko's color-field philosophy share a ~60% cognitive overlap in how both treat sustained, low-frequency states as possessing tactile warmth and organic density—mapping deep emotional resonance to dark maroons, terracotta, and warm autumn earth tones rather than cool blues. The 40% friction occurs when activity sharpens: where Rothko remains within a warm, luminous spectrum using feathered cadmium orange and yellow glows, your brain demands a stark thermal and structural jump, translating sharp transients into razor-thin, high-contrast cuts of cold neon blue, electric cyan, and stark white.

---

## Rothko and cross-modal perception

Rothko was a self-taught mandolin player and pianist. Music, particularly Mozart's *Don Giovanni*, influenced him throughout his career. A college student who stayed in Rothko's flat recalled him lying on the couch for hours "saying nothing, just contemplating or looking at one of his pictures that was hanging up and listening to music." He painted in a studio saturated with music, using musical expression to arrive at emotional realisation.

> *"I became a painter because I wanted to raise painting to the level of poignancy of music and poetry."*

He is not formally diagnosed as synesthetic or neurodivergent. But his work is studied through both lenses:

### Sarno (2006) — "Mark Rothko: A Cross-Modal Approach"

Ann Sarno's paper (*Elements*, Boston College, Spring 2006) is the closest academic work to what Prism does. She manually identified cross-modal dimensions in Rothko's paintings through art criticism, psychology experiments, physics, and acoustics:

| Sarno's dimension | Musical property | Rothko's use | Prism equivalent |
|---|---|---|---|
| **Gravity** | Weight, heaviness | Band proportions, hovering vs grounded forms | **Motion** (band count + proportions) |
| **Volume** | Loudness, saturation | Saturation as emotional force — not hue | **Saturation** (energy mapping) |
| **Pitch/Lightness** | Frequency, register | Bright = high energy, dark = low | **Brightness** (r=0.71 — our strongest signal) |
| **Ballistic vs Sustained** | Staccato vs legato | Edge sharpness, paint application | **Texture** (edge softness) |

Key quotes from Sarno:

> *"Rothko's compositions do not rely on color tone alone to communicate. Saturation and volume are essential to the emotional force of his work."*

> *"Saturation [of color] is comparable to volume [of sound] in many respects."*

> *"Color-emotion associations were not due predominately to hue (i.e. the spectral wavelength) but to the degree of saturation and brightness of the color."* (citing D'Andrade & Egan, 1974)

That last point is exactly what our model found — **brightness is the strongest signal, hue is the weakest**. The network independently converged on the same hierarchy Sarno identified through art criticism.

Sarno also cites research showing "auditory stimuli that are lower in frequency typically evoke visual sensations of stimuli that are darker, and auditory stimuli that are higher in frequency typically evoke visual sensations of stimuli that are lighter." This is our octave-to-brightness proxy target — and it produced the highest correlation in the model.

### Edgar (2026) — "Bathing in Colour: Mark Rothko and Monotropism"

Helen Edgar's piece connects Rothko to **monotropism** — an autism-related attention theory where cognitive resources narrow into deep, sustained focus rather than distributing broadly. She describes lying on the floor of the Tate Modern's Rothko room, letting the Seagram Murals' dark reds wash through her as a whole-body synaesthetic experience:

> "The colours did not stay at a distance as something to look at; they felt as though they entered my body, with an affective force and pull, creating an atmosphere that was both calming and intense."

She frames Rothko's colour fields as creating a **monotropic plateau** — a sustained sensory environment that rewards deep immersion rather than scanning. The paintings work precisely because they don't resolve — they hold you in an intensity that deepens rather than concludes.

This connects to why the Rothko format fits Prism: the bands aren't decorative, they're an immersive format that invites sustained attention. For neurodivergent users especially, the colour field is a more natural representation of "what this melody feels like" than a chart or a number.

---

## How Prism relates

Sarno analysed one artist's output by hand. We trained a neural network on 956 melodies and it found the same dimensions computationally. Three different paths — personal chromesthetic intuition, academic art criticism, and machine learning — arrived at the same cross-modal structure.

**Where Prism goes further:**
- Sarno described the phenomenon; we built a model that produces it
- Her analysis is fixed to Rothko's palette; ours adapts to anyone's
- The personalisation loop (Phase 9) lets individual users calibrate their own colour-sound mapping — no "correct" answer, just their perception
- The reverse direction (image → melody) is new: Sarno couldn't play a Rothko painting, but we can decode one through the latent space

### Actionable improvements from the paper (Phase 10)

Things we can apply to enrich the model, drawn from Sarno's analysis and her cited research:

- **Interval direction + size → brightness** (Hubbard 1996) — ascending intervals should produce lighter visuals, descending darker. More precise than averaging octave. We have the note sequence already.
- **Ballistic vs sustained → split texture into attack + sustain** — short staccato notes = high attack, long legato = high sustain. Two dimensions instead of one. Derivable from note duration distributions.
- **Saturation from note density** — Sarno shows saturation carries more emotional weight than hue. Many notes per bar = loud = high saturation. Fixes our flat saturation prediction.
- **Gravity as vertical band position** — a heavy melody should produce mass at the bottom; a light one floats up. This is a layout dimension, not a colour one.
- **Interval variance → band contrast** — leapy melodies get dramatic colour jumps between Rothko bands; stepwise melodies get subtle shifts.
- **Cross-cultural baselines** (Hupka et al. 1997) — better-grounded default colour-emotion palette before personalisation kicks in.

See PLAN.md Phase 10 for the full table with effort/impact ratings.

---

## Sources

- Sarno, Ann. "Mark Rothko: A Cross-Modal Approach." *Elements*, Boston College, Spring 2006. [PDF](https://ejournals.bc.edu/index.php/elements/article/download/8944/8064/15151)
- Edgar, Helen. "Bathing in Colour: Mark Rothko, Monotropism and Neuroqueering the Body without Organs." *More Realms*, 2026. [Link](https://morerealms.com/bathing-in-colour-mark-rothko-monotropism-and-neuroqueering-the-body-without-organs/)
- D'Andrade, R. & Egan, M. (1974). Color-emotion associations. Cited in Sarno.
- Hubbard, Timothy L. "Synesthesia-like mappings of lightness, pitch and melodic interval." *American Journal of Psychology*, 109:2, 1996.
