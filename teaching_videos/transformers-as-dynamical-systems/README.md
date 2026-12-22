# Transformers as Dynamical Systems

**New Ways to Think About Familiar Things**

A standalone piece. The overarching identity is a lens, not a series: each
film under it stands on its own.

A 3 min 34 s cinematic animation for narration. Browser-based, Three.js,
1920×1080 at 60 fps, deterministic, and recordable.

It is not a website and not an interactive explainer. It is a single
continuous shot. It opens in a room, on a glass tank standing on a table,
and goes inside it: one population of particles acted on by two named
forces, re-cast as a transformer's embedding space, mixed by attention,
folded by an MLP, and finally reduced to the trajectories it leaves behind —
which is where the question the film is about actually lives.

---

## Running it

ES modules need an `http://` origin, so open it through the bundled server:

```bash
./serve.sh              # http://127.0.0.1:8123/
```

Or build a single self-contained file that opens by double-clicking:

```bash
node tools/build-standalone.mjs
open dist/transformers-as-dynamical-systems.html
```

The standalone build inlines Three.js, every module and the stylesheet. It has
no external references at all, so it works from `file://`, from a USB stick, or
dropped into an editor's media folder.

Three.js r169 is vendored in `vendor/`. There is nothing to install.

---

## Controls

Transport fades out after a couple of idle seconds so a screen recording stays
clean; `?clean=1` removes it entirely.

| key | |
|---|---|
| `space` | play / pause |
| `R` | restart |
| `←` `→` | ±2 s (`shift` for ±10 s) |
| `1`–`7` | jump to a scene |
| `S` | save this frame as a 1920×1080 PNG |
| `V` | start / stop WebM recording |
| `shift`+`E` | write the whole film as numbered PNGs (Chromium) |
| `H` | diagnostics |
| `C` | hide the transport |
| `L` | lock to one simulation step per frame |
| `esc` | stop a sequence export |

### URL parameters

`?t=90` start at a timecode · `?scene=4` start at a scene · `?clean=1` no
transport · `?paused=1` do not autoplay · `?lock=1` locked timing · `?hud=1`
diagnostics.

---

## Recording

Three routes, in increasing order of fidelity.

**Screen capture** — open `?clean=1` full-screen and record with QuickTime or
OBS. Simplest, and the only one that needs nothing from the page.

**WebM (`V`)** — captures the canvas *and* the HTML typography, composited, at
26 Mbit/s VP9. The timeline locks to one step per captured frame while
recording, so no frames are dropped; the file plays at whatever rate the
machine sustained. On a machine holding 60 fps it is exact.

**PNG sequence (`shift`+`E`)** — pick a folder and every frame is written as
`frame_00000.png`, rendered one fixed step at a time regardless of how long
each takes. This is the master: exactly 12,840 frames at a true 60 fps,
independent of machine speed. It also runs to tens of gigabytes, so point it
at a scratch disk and assemble with:

```bash
ffmpeg -framerate 60 -i frame_%05d.png -c:v prores_ks -profile:v 3 transformers-as-dynamical-systems.mov
```

All three composite the WebGL render with the DOM typography first, so an
export always matches what is on screen.

---

## The sequence

| | scene | seconds | |
|---|---|---|---|
| 1 | A tank of particles | 0 – 30 | a dark room, a table, a glass tank; one unbroken push from across the room to inside the glass, where a distant shimmer resolves into thousands of separate points |
| 2 | The two forces | 30 – 68 | the neighbour graph becomes a spring network, so a disturbance propagates; then gravity, acting on everything at once, and the cloud settles under it. Three particles carry a free-body diagram throughout. Ends held, with both forces drawn |
| 3 | The trajectories | 68 – 104 | released, the system evolves under exactly those two forces; then arrows, graph, field, tank and time itself are withdrawn, leaving only the record of where everything went |
| 4 | Into an embedding space | 104 – 129 | the same particles are re-cast: a few hundred draw a coordinate frame, most retreat into a dim shell, six become the tokens of "The cat sat on the mat" |
| 5 | Attention as interaction | 129 – 154 | real scaled dot-product attention over the token positions, with the whole computation drawn in the right margin: q, k and v per token, the 6 × 6 weight matrix, the attention output, and the displacement it adds to each token's position. One particle isolated to show it moved because the others did; a particle moved by others beside one moving alone |
| 6 | The MLP as an external field | 154 – 179 | one rule evaluated at every particle independently. The panel builds the MLP in the same margin — 3 dimensions projected up to 8, through the nonlinearity, back down to a displacement — then the two operations alternate layer by layer, each layer with its own weights and its own job, and the six tokens leave a record at the scale of the layers rather than the frame |
| 7 | The inverse problem again | 179 – 211 | the trajectories are frozen, recorded and scanned; a second, much smaller system is set beside the first and both run in parallel |

Closing fade ends at 214 s.

Scene lengths are set in `SCENES` in `js/core/config.js`. A scene whose
choreography was written against a different span carries a `ref` field; the
director scales the `local` seconds it hands that scene, so a scene can be
stretched to fit a narration track without rewriting the beat times inside
it.

---

## How it is put together

```
index.html            the 1920×1080 stage, letterboxed and scaled
css/stage.css         typography and transport
js/main.js            boot, stage fitting, transport, the frame loop
js/cues.js            every word that appears on screen, with its second

js/core/
  config.js           palette, counts, the scene timetable — the dial board
  director.js         the clock, the scene list, the cross-scene tracks
  world.js            the one persistent particle population
  transformer.js      attention, the MLP field, the simpler mixing rule
  camera-rig.js       one Catmull–Rom track for the whole film
  post.js             bright pass, bloom pyramid, tone map, grain
  panel.js            the 2-D instrument panel: canvas, primitives, bar scales
  displacement.js     Δx drawn on the particle it was computed for
  layer-path.js       where each token was after each operation
  points.js trails.js lines.js arrows.js axes.js labels.js room.js
  attention-beams.js field-viz.js ghost-trails.js overlay.js
  track.js math.js exporter.js

js/diagrams/          what the panel draws
  attention.js        q, k, v → the N × N matrix → A·v → Δx
  mlp.js              x → tanh(W₁x + b) → W₂h → Δx
  alternation.js      both operations, in turn, writing to one stream

js/scenes/            one module per scene: forces(), draw(), enter()
tools/                dev server, syntax check, contact sheet, bundler
vendor/three.module.js
```

### Three ideas hold it together

**One population.** `World` is created once, with 3,000 particles filling the
tank. Scene 1's suspension, scene 4's coordinate frame and scene 7's
trajectories are the *same indices* in different roles. The six tokens are chosen at initialisation, so
they have been on screen since the first second. Nothing is ever destroyed and
rebuilt — that is what makes six scenes read as one take.

**Forces, not keyframes.** Scenes do not move particles. They add forces to a
shared accumulator, and `World.integrate` advances a single continuous state.
Positions therefore cannot jump at a scene boundary even when the physics
changes completely. Anything that must stay continuous *across* boundaries —
trail brightness, haze, bloom, the fade — is a keyframed `Track` owned by the
director rather than by any scene.

**Determinism.** The simulation only ever advances in fixed 1/60 s steps. Every
random value comes from a seeded `mulberry32`. The background flow and all
oscillators use a polynomial sine rather than `Math.sin`, whose last bit is not
specified by the language — so a re-render in another browser produces the same
frames. Seeking backwards replays from zero rather than interpolating, so any
timecode has exactly one state.

### The mechanics are real, and they are on screen

`transformer.js` computes scaled dot-product attention over the token
particles' live positions, with fixed seeded Q/K/V matrices, a causal mask and
a hand-set bias that nudges the pattern toward the reading a narrator will
describe ("sat" looking back at "cat"). The MLP is `W2 · tanh(W1 x + b)` with
an eight-unit hidden layer, evaluated per particle. When a token moves, what it
attends to changes. The matrices are not trained, but the shape of both
computations is honest: attention mixes across tokens, the MLP acts on each
alone.

Scenes 5 and 6 open the right margin and draw that arithmetic beside the motion
it causes. Both operations expose a *trace* — every intermediate kept in
reusable buffers — and the panel and the arrows in the space read from the same
trace. Neither keeps its own copy of the maths, so the two cannot drift apart:
move a particle and the matrix changes; change the matrix and the arrows turn.

The chain the panel draws is the residual stream:

```
attention   Δx = A·v − x               a weighted average of what it attends to
MLP         Δx = W₂ tanh(W₁x + b)      computed from that token alone
both        x ← x + Δx
```

Attention's `− x` is exact rather than cosmetic. The value projection `Wv` is
deliberately close to the identity, so `v ≈ x`; since every attention row sums
to one, `Σⱼ Aᵢⱼvⱼ − xᵢ = Σⱼ Aᵢⱼ(xⱼ − xᵢ)`. That identity is the whole metaphor,
and it is why the film can say attention *is* an inter-particle interaction
rather than merely resembles one. Pull `Wv` away from the identity and the panel
still reads, but the arrows stop meaning what the panel says they mean.

The margin is opened by `CameraRig.shift`, a skew on the projection matrix
rather than a camera move: the view direction, the depth sort and the
perspective are untouched, only where the frame is cropped from the frustum
changes. `Overlay.shift` carries the typography with it, so a caption written at
x 0.5 stays centred over the space rather than over the whole frame.

### Every layer has its own weights

A stack that reuses one set of weights applies the same displacement to the same
token every layer, so it produces a steady drift and the tokens' positions
*relative to each other* never change. That is not what a transformer does.
`LAYER_WEIGHTS` holds one seeded set per layer, and `LAYER_BIAS` gives each
layer a different, legible job on top of the live scores:

| layer | attends to |
|---|---|
| 0 | the noun it belongs to — the one scene 5 narrates |
| 1 | the token just before it: a local window |
| 2 | the first token: the attention sink every decoder grows |
| 3 | the verb |
| 4 | itself, so attention idles and the MLP does the work |
| 5 | the nouns |

The alternation panel draws whichever matrix is running, so the change is
visible rather than asserted, and it prints what that layer is looking for.

### Two records, at two scales

The live trails show motion at the scale of a frame. During the alternation that
is the wrong scale: a layer takes five seconds, and what matters is not the
wobble inside one but the step to the next. `LayerPath` keeps a second record at
the scale of the computation — one position per token per operation — and draws
it as a polyline whose legs are tinted by *which* operation made them. Read
along one token, it is the film's claim as a single object: a cyan leg, a violet
leg, a cyan leg, each one a displacement some arithmetic in the margin produced.

`World.trailWeight` gates trails per particle, separately from the particle's
own alpha, so the dust can stay present as a space while its history goes quiet.
The ring buffer keeps recording either way, so scene 7 can still capture a path
that was never shown.

---

## Tuning

Nearly everything worth changing is in **`js/core/config.js`**: palette,
particle count, the scene timetable, bloom and grain. Change `SCENES` there and
the transport, the scrub markers and the scene dispatch all follow.

The camera is one array of keyframes at the top of **`js/core/camera-rig.js`** —
time, position, look-at, field of view, and whether the segment eases or
glides. The cross-scene brightness curves are the `TRACKS` table at the top of
**`js/core/director.js`**. All on-screen text is **`js/cues.js`**.

Two review aids:

```bash
node --experimental-vm-modules tools/check.mjs      # parse every module
```

```js
await import('/tools/contact-sheet.js');            // in the console
await sheet([5, 22, 40, 60, 95, 145], 3);           // a grid of frames
```

The contact sheet renders any set of timecodes into one image, which is a much
faster way to judge an act than scrubbing through it.

---

## Notes and honest limits

- Particle trails are one-pixel GL lines. They are delicate by design and lean
  on the bloom for weight; there is no ribbon geometry, so they do not thicken
  as the camera closes in. Attention beams fake width with three offset strands.
- Scene 6 is a conceptual illustration of model-agnostic distillation. The two
  systems are not claimed to compute the same function, and the closing line
  says so.
- The sentence is set in the system sans — Inter if installed, otherwise the
  platform UI face. No web fonts are fetched, so the film works offline; on a
  machine without Inter the typography shifts slightly but the layout holds.
- A full backwards seek replays ~12,800 steps and takes about nine seconds. It
  runs in slices with a progress read-out rather than freezing the page.
- The room is contour line art, not geometry: no surfaces and no lighting, so
  it shares the film's vocabulary instead of becoming the one object in it
  obeying different rules. Its line batch uses its own near-zero depth haze —
  the film's fog curve is tuned for a 60-unit volume and would erase a wall
  600 units away.
- Gravity is drawn at a strength chosen to read, not to be survived: it settles
  the cloud by about a sixth of the tank's height and holds there. Left at a
  realistic strength against this containment it piles everything on the floor
  within ten seconds and the trajectories that follow stop being varied.
- **The panel's one fudge is LayerNorm.** The tokens are tethered to their place
  in the layer by a spring, and the panel says so in as many words. Without
  something playing that part, iterating `x ← x + a(A·v − x)` walks every token
  onto the same point and the sentence becomes a dot. A real block uses
  LayerNorm to hold the residual stream to scale; a spring is the cheapest
  honest stand-in, and naming it beats hoping nobody asks.
- The hidden layer is eight units wide because eight bars fit. A real block is a
  few thousand. The panel prints the number rather than implying one.
- Every bar in every panel shares one scale table (`SCALES` in `panel.js`). The
  MLP displaces a token about two and a half times as far as attention does in
  this toy, and the alternation panel shows that honestly instead of letting
  each diagram pick a scale that flatters its own bars. It also says "both Δx to
  one scale" on the page, because side-by-side bars are a claim.
- Vectors are drawn as signed bars, not digits: at this size digits would be
  unreadable and would invite the viewer to read rather than watch. The one
  place the panel prints actual numbers is a single attention row, where there
  is room for them.
- **The common translation is dropped at each layer.** Once every layer has its
  own weights the stack produces a net drift as well as a rearrangement, and
  over five layers that walks the sentence out of a frame whose right third is
  already spoken for. The ratchet advances each anchor toward where the layer
  left the token *minus the mean of all six moves*. This is a framing decision,
  not a claim about transformers: the translation carries no information about
  the computation, and how the tokens move relative to each other is the whole
  subject. Measured: without it the centroid walks 9 units left over the
  alternation; with it, it holds within about a unit.
- During the alternation the live token trails stand down to a fifth and the
  layer path carries the trajectory. Both at full strength puts a straight chord
  on top of every curve it is a summary of, which reads as a mistake rather than
  as two scales of the same journey. The attention beams and the ghost axes
  stand down there too — they explained a single layer, and once the layers are
  the subject they are the brightest thing competing with the six paths.
- The panel is a 2-D canvas composited over the render, deliberately outside the
  bloom chain: it is a reading of the space, not a thing inside it, and keeping
  it unglowed is what says so. It costs about 0.2 ms a frame and no GL
  resources. The space is faded out beneath it by a long horizontal scrim —
  without it the coordinate frame, which is 27 units long and crosses the whole
  frame at these focal lengths, runs straight through the matrix.
