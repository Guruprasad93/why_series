/**
 * cues.js — every word that appears on screen, with its exact second.
 *
 * Kept in one file on purpose. The film is meant to be narrated, so the
 * typography has to stay out of the way: a title, one question, a handful
 * of operation labels, three closing lines. Nothing is explained in text
 * that the narrator will explain better.
 */

export function registerCues(overlay) {
  overlay
    /* ---------------------- 1. the universe ---------------------- */
    .cue({
      t: 3.0, in: 1.7, hold: 4.6, out: 1.6, cls: 'eyebrow',
      x: 0.5, y: 0.454, rise: 10, blur: 5,
      html: 'New ways to think about familiar things',
    })
    .cue({
      t: 3.7, in: 1.9, hold: 4.2, out: 1.7, cls: 'title',
      x: 0.5, y: 0.541, rise: 20, blur: 9,
      html: 'Transformers as Dynamical Systems',
    })

    /* ------------------ 2. the inverse problem ------------------ */
    .cue({
      t: 76.0, in: 1.6, hold: 3.6, out: 1.6, cls: 'question',
      x: 0.5, y: 0.178, rise: 18, blur: 8, rule: true,
      html: 'Given only the trajectories,<br>can we recover the forces?',
    })
    .cue({
      t: 87.0, in: 1.0, hold: 2.6, out: 1.3, cls: 'micro',
      x: 0.5, y: 0.305, rise: 8, blur: 4,
      html: 'the inverse problem',
    })

    /* -------------------- 3. embedding space -------------------- */
    .cue({
      t: 121.4, in: 1.3, hold: 3.8, out: 1.5, cls: 'micro',
      x: 0.5, y: 0.886, rise: 8, blur: 4,
      html: '<span class="faint">showing</span> three <span class="faint">of</span> 512 <span class="faint">dimensions</span>',
    })

    /* ------------------------ 4. attention ------------------------ */
    .cue({
      t: 130.8, in: 0.9, hold: 3.2, out: 1.2, cls: 'micro',
      x: 0.5, y: 0.108, rise: 7, blur: 4, html: 'attention',
    })
    .cue({
      t: 141.4, in: 1.1, hold: 3.2, out: 1.3, cls: 'caption',
      x: 0.5, y: 0.872, rise: 12, blur: 6,
      html: 'it moves because the others did',
    })
    .cue({
      t: 147.4, in: 1.0, hold: 2.8, out: 1.1, cls: 'caption',
      x: 0.5, y: 0.872, rise: 12, blur: 6,
      html: '<span class="accent">moved by others</span><span class="faint">&nbsp;&nbsp;·&nbsp;&nbsp;</span><span class="gold">moving alone</span>',
    })

    /* --------------------------- 5. MLP --------------------------- */
    .cue({
      t: 157.4, in: 0.9, hold: 3.4, out: 1.2, cls: 'micro',
      x: 0.5, y: 0.108, rise: 7, blur: 4, html: 'the same map, everywhere',
    });

  // The alternation, called out on the beat it happens.
  const beats = [
    [162.05, 'attention'], [164.55, 'MLP'],
    [167.05, 'attention'], [169.55, 'MLP'],
    [172.05, 'attention'], [174.55, 'MLP'],
    [179.05, 'attention'], [181.55, 'MLP'],
    [184.05, 'attention'], [186.55, 'MLP'],
  ];
  for (const [t, word] of beats) {
    overlay.cue({
      t, in: 0.32, hold: 1.26, out: 0.42, cls: 'micro',
      x: 0.5, y: 0.108, rise: 5, blur: 3, html: word,
    });
  }
  const layers = [[162.0, 'layer one'], [167.0, 'layer two'], [172.0, 'layer three']];
  for (const [t, word] of layers) {
    overlay.cue({
      t, in: 0.6, hold: 3.6, out: 0.8, cls: 'micro',
      x: 0.5, y: 0.152, rise: 4, blur: 3,
      html: `<span class="faint">${word}</span>`,
    });
  }

  overlay
    /* --------------------- 6. the inverse problem --------------------- */
    .cue({
      t: 190.8, in: 1.2, hold: 3.2, out: 1.4, cls: 'caption',
      x: 0.5, y: 0.872, rise: 12, blur: 6,
      html: 'the trajectories are all we observe',
    })
    .cue({
      t: 200.6, in: 1.0, hold: 7.6, out: 1.5, cls: 'micro',
      x: 0.278, y: 0.335, rise: 7, blur: 4, html: 'transformer',
    })
    .cue({
      t: 200.6, in: 1.0, hold: 7.6, out: 1.5, cls: 'micro',
      x: 0.722, y: 0.335, rise: 7, blur: 4, html: 'a simpler mechanism',
    })
    .cue({
      t: 202.6, in: 1.2, hold: 2.9, out: 1.2, cls: 'caption',
      x: 0.5, y: 0.876, rise: 12, blur: 6,
      html: 'a smaller mechanism, fitted to the same trajectories',
    })
    .cue({
      t: 207.0, in: 1.2, hold: 2.8, out: 1.6, cls: 'caption',
      x: 0.5, y: 0.876, rise: 12, blur: 6,
      html: 'not the same computation <span class="faint">—</span> the same behaviour',
    });

  return overlay;
}
