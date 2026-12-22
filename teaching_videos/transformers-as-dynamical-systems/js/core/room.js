/**
 * room.js — the room, the table, and the tank, drawn as line art.
 *
 * The film opens on a physical place so that "imagine a large tank filled
 * with thousands of particles" has something to land on. It is drawn as
 * contours only — no surfaces, no shading — for two reasons: a lit mesh
 * would be the one object in the film obeying different rules, and a thin
 * glowing line is already the film's vocabulary for structure.
 *
 * The geometry is built once into a static list of segments, each tagged
 * with a group ('room' or 'tank') and a weight. Drawing re-emits them with
 * a per-group alpha, so the room can leave while the tank stays: the tank
 * is the boundary the physics happens inside, and it holds until the film
 * goes abstract.
 *
 * Depth haze is almost off for this batch. The rest of the film lives in a
 * 60-unit volume; the far wall is 600 units away, and the shared fog curve
 * would erase it completely.
 */

import * as THREE from '../../vendor/three.module.js';
import { DynamicLines } from './lines.js';
import { TANK, PALETTE } from './config.js';
import { hexToLinear } from './world.js';

const ROOM_COL = hexToLinear(PALETTE.dust);
const GLASS_COL = hexToLinear(PALETTE.ice);
const WINDOW_COL = hexToLinear(PALETTE.cyan);

export class Room {
  constructor() {
    this.segs = [];
    this._build();

    this.lines = new DynamicLines(this.segs.length + 8, {
      renderOrder: 4,
      fog: 0.00085,      // the room is 600 units deep; the film's fog is not
      nearFade: 2.0,
    });
    this.object = this.lines.object;
    this.roomAlpha = 0;
    this.tankAlpha = 0;
  }

  /** @param group 'room' | 'tank'  @param w relative weight */
  _seg(group, w, col, ax, ay, az, bx, by, bz) {
    this.segs.push({ group, w, col, a: [ax, ay, az], b: [bx, by, bz] });
  }

  _rect(group, w, col, pts) {
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i], q = pts[(i + 1) % pts.length];
      this._seg(group, w, col, p[0], p[1], p[2], q[0], q[1], q[2]);
    }
  }

  _build() {
    const R = TANK.room, T = TANK.table;
    const [hx, hy, hz] = TANK.half;
    const yb = T.top, yt = T.top + hy * 2;      // tank base and rim heights
    const wx = R.window.x, wy = R.window.y, bz = R.back;

    /* ------------------------------ shell ----------------------------- */
    // Only the junctions that say "interior". A full wireframe box reads
    // as a crate; what makes a room is where surfaces meet.
    this._seg('room', 0.713, ROOM_COL, -R.wall, R.floor, bz, R.wall, R.floor, bz);
    this._seg('room', 0.465, ROOM_COL, -R.wall, R.floor, bz, -R.wall, R.floor, 340);
    this._seg('room', 0.465, ROOM_COL, R.wall, R.floor, bz, R.wall, R.floor, 340);
    this._seg('room', 0.589, ROOM_COL, -R.wall, R.floor, bz, -R.wall, R.ceiling, bz);
    this._seg('room', 0.589, ROOM_COL, R.wall, R.floor, bz, R.wall, R.ceiling, bz);
    this._seg('room', 0.403, ROOM_COL, -R.wall, R.ceiling, bz, R.wall, R.ceiling, bz);
    // Skirting. One line, and the back wall becomes a surface rather than
    // the empty space between two corners.
    this._seg('room', 0.465, ROOM_COL, -R.wall, R.floor + 26, bz, R.wall, R.floor + 26, bz);

    /* ----------------------------- window ----------------------------- */
    const z = bz + 1;
    this._rect('room', 0.775, WINDOW_COL, [
      [wx[0], wy[0], z], [wx[1], wy[0], z], [wx[1], wy[1], z], [wx[0], wy[1], z],
    ]);
    const mx = (wx[0] + wx[1]) / 2, my = (wy[0] + wy[1]) / 2;
    this._seg('room', 0.527, WINDOW_COL, mx, wy[0], z, mx, wy[1], z);
    this._seg('room', 0.527, WINDOW_COL, wx[0], my, z, wx[1], my, z);
    // Sill.
    this._seg('room', 0.682, WINDOW_COL, wx[0] - 14, wy[0] - 9, z, wx[1] + 14, wy[0] - 9, z);

    // The light it lets in, landing on the floor. Four lines, and the room
    // stops being a wireframe and becomes somewhere with a time of day.
    const sx = -120, sz = 170, sk = -70, dz = 240;
    this._rect('room', 0.527, WINDOW_COL, [
      [wx[0] + sx, R.floor, bz + sz], [wx[1] + sx, R.floor, bz + sz],
      [wx[1] + sx + sk, R.floor, bz + sz + dz], [wx[0] + sx + sk, R.floor, bz + sz + dz],
    ]);
    this._seg('room', 0.31, WINDOW_COL,
      mx + sx, R.floor, bz + sz, mx + sx + sk, R.floor, bz + sz + dz);

    /* ----------------------------- table ------------------------------ */
    const [tx, tz] = T.half;
    const corners = [[-tx, tz], [tx, tz], [tx, -tz], [-tx, -tz]];
    this._rect('room', 0.961, ROOM_COL, corners.map(([x, zz]) => [x, T.top, zz]));
    this._rect('room', 0.62, ROOM_COL, corners.map(([x, zz]) => [x, T.apron, zz]));
    for (const [x, zz] of corners) {
      this._seg('room', 0.62, ROOM_COL, x, T.top, zz, x, T.apron, zz);
      const lx = x - Math.sign(x) * T.legInset;
      const lz = zz - Math.sign(zz) * T.legInset;
      this._seg('room', 0.558, ROOM_COL, lx, T.apron, lz, lx, T.legFoot, lz);
    }

    /* ----------------------------- chair ------------------------------ */
    // One more piece of furniture is the difference between "a table in a
    // void" and "a room someone works in".
    const cx = 250, cz = -100, seat = R.floor + 104, backTop = R.floor + 212, cs = 46;
    const sq = [[cx - cs, cz + cs], [cx + cs, cz + cs], [cx + cs, cz - cs], [cx - cs, cz - cs]];
    this._rect('room', 0.527, ROOM_COL, sq.map(([x, zz]) => [x, seat, zz]));
    for (const [x, zz] of sq) this._seg('room', 0.465, ROOM_COL, x, seat, zz, x, R.floor, zz);
    this._seg('room', 0.496, ROOM_COL, cx - cs, seat, cz + cs, cx - cs, backTop, cz + cs);
    this._seg('room', 0.496, ROOM_COL, cx + cs, seat, cz + cs, cx + cs, backTop, cz + cs);
    this._seg('room', 0.496, ROOM_COL, cx - cs, backTop, cz + cs, cx + cs, backTop, cz + cs);

    /* --------------------------- on the wall --------------------------- */
    const px = [-430, -235], py = [55, 192];
    this._rect('room', 0.465, ROOM_COL, [
      [px[0], py[0], z], [px[1], py[0], z], [px[1], py[1], z], [px[0], py[1], z],
    ]);
    this._rect('room', 0.295, ROOM_COL, [
      [px[0] + 13, py[0] + 13, z], [px[1] - 13, py[0] + 13, z],
      [px[1] - 13, py[1] - 13, z], [px[0] + 13, py[1] - 13, z],
    ]);

    /* ------------------------------ lamp ------------------------------ */
    // Hung off to one side so it never crosses the tank on the way in.
    const lx = 120, lz = -215, shade = 158;
    this._seg('room', 0.403, ROOM_COL, lx, R.ceiling, lz, lx, shade + 34, lz);
    const ring = (y, r, w) => {
      const pts = [];
      for (let i = 0; i < 10; i++) {
        const a2 = (i / 10) * Math.PI * 2;
        pts.push([lx + Math.cos(a2) * r, y, lz + Math.sin(a2) * r]);
      }
      this._rect('room', w, WINDOW_COL, pts);
    };
    ring(shade + 34, 9, 0.26);
    ring(shade, 30, 0.34);
    for (let i = 0; i < 10; i += 2) {
      const a2 = (i / 10) * Math.PI * 2;
      this._seg('room', 0.341, WINDOW_COL,
        lx + Math.cos(a2) * 9, shade + 34, lz + Math.sin(a2) * 9,
        lx + Math.cos(a2) * 30, shade, lz + Math.sin(a2) * 30);
    }

    /* ------------------------------ tank ------------------------------ */
    const base = [[-hx, yb, -hz], [hx, yb, -hz], [hx, yb, hz], [-hx, yb, hz]];
    const top = base.map(([x, , zz]) => [x, yt, zz]);
    this._rect('tank', 0.66, GLASS_COL, base);
    this._rect('tank', 1.0, GLASS_COL, top);                       // the rim reads first
    this._rect('tank', 0.82, GLASS_COL, top.map(([x, y, zz]) => {  // glass thickness
      const s = 1 - TANK.rim / hx;
      return [x * s, y, zz * (1 - TANK.rim / hz)];
    }));
    for (let i = 0; i < 4; i++) {
      this._seg('tank', 0.78, GLASS_COL, base[i][0], yb, base[i][2], top[i][0], yt, top[i][2]);
    }

    /* --------------------------- falloff ---------------------------- */
    // Everything in the room dims with distance from the window, so the
    // drawing has a light source instead of a uniform stroke weight.
    const lightX = mx, lightY = my, lightZ = bz;
    for (const s of this.segs) {
      if (s.group !== 'room') continue;
      const cxm = (s.a[0] + s.b[0]) / 2, cym = (s.a[1] + s.b[1]) / 2, czm = (s.a[2] + s.b[2]) / 2;
      const d = Math.hypot(cxm - lightX, cym - lightY, czm - lightZ);
      s.w *= 0.42 + 0.58 * Math.exp(-d / 620);
    }
  }

  /**
   * Re-emit the geometry at the current alphas.
   * Both are plain multipliers; 0 for either removes that group entirely.
   */
  draw({ room = this.roomAlpha, tank = this.tankAlpha } = {}) {
    this.roomAlpha = room;
    this.tankAlpha = tank;
    const L = this.lines;
    L.begin();
    if (room > 0.002 || tank > 0.002) {
      for (const s of this.segs) {
        const a = (s.group === 'tank' ? tank : room) * s.w;
        if (a <= 0.003) continue;
        L.add(s.a[0], s.a[1], s.a[2], s.b[0], s.b[1], s.b[2],
          s.col[0], s.col[1], s.col[2], a);
      }
    }
    L.end();
  }

  set strength(v) { this.lines.strength = v; }
  get strength() { return this.lines.strength; }
}
