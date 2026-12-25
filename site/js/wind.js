// The wind: one continuous field of dots and dashes, drawn with
// WebGL like the backs of the cards side by side, without their logos.
//
// Dots and dashes are carried together by the wind, as one sheet, so they
// keep the spacing they have on paper. Gusts push them downwind, then they
// are drawn back. Each keeps the colors of the card it comes from.
// A revealed cell gets the clearing and the logo of the back of its card.

import { hexToRgb, loadImage, logoUrl } from "./data.js";

// Where a map that does not wrap around dissolves, in cells from its center.
const EDGE = 7.45;
const LOGO_ATLAS_SIZE = 256;
// The land under the wind: its color, and the width of its picture in pixels.
export const LAND_COLOR = "#10315c";
const LAND_SIZE = 4096;
// Seconds for the wind to settle when paused, or to rise again.
const PAUSE_TIME = 1.2;
// Ways for the wind to rise when the page opens, see intro, and in seconds,
// how long each waits for the coasts to be drawn first.
export const INTROS = { rise: 0, sea: 0, land: 0, coasts: 1.6 };
// How fast the map slows down once released, per second.
const FRICTION = 5;
// Zooming out of the whole map with the wheel: the part of the zoom that does
// nothing (2 times), then the screens slid sideways per unit of zoom (e times).
const ZOOM_SLACK = Math.log(2);
const SLIDE = 0.35;

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const mod = (v, n) => ((v % n) + n) % n;
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

function compile(gl, vs, fs) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader));
    }
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  const uniforms = {};
  const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < count; i++) {
    const name = gl.getActiveUniform(program, i).name.replace("[0]", "");
    uniforms[name] = gl.getUniformLocation(program, name);
  }
  return { program, uniforms };
}

const MAP = `
uniform sampler2D uCells;
uniform vec4 uGrid;  // left, bottom, width, height of the map, in cells
uniform float uWrap; // 1 when the left and right sides of the map are the same place
uniform vec2 uCenter;
uniform vec2 uScale;
uniform float uShift;

// Difference between two x, the short way around.
float across(float dx) {
  return uWrap > 0.5 ? mod(dx + uGrid.z * 0.5, uGrid.z) - uGrid.z * 0.5 : dx;
}

vec2 wrapCell(vec2 cell) {
  if (uWrap > 0.5) cell.x = mod(cell.x - uGrid.x, uGrid.z) + uGrid.x;
  return cell;
}

// Red: how much the cell is revealed. Green: its mood. Blue: whether it has a card.
vec4 cellInfo(vec2 cell) {
  return texelFetch(uCells, clamp(ivec2(wrapCell(cell) - uGrid.xy), ivec2(0), ivec2(uGrid.zw) - 1), 0);
}

// Where a point of the map is on screen.
vec4 project(vec2 p) {
  return vec4((p + vec2(uShift, 0.0) - uCenter) * uScale, 0.0, 1.0);
}
`;

// The land under the wind, and how much the wind fades over it and over the sea.
const LAND_AT = `
uniform sampler2D uLandMask;
uniform float uHasLand;
uniform float uLandDim;
uniform float uSeaDim;

// How much a point of the map is over land, from 0 to 1 with a soft coast.
float landAt(vec2 p) {
  if (uHasLand < 0.5) return 0.0;
  vec2 place = (p - uGrid.xy) / uGrid.zw;
  return smoothstep(0.3, 0.7, textureLod(uLandMask, vec2(place.x, 1.0 - place.y), 0.0).r);
}

float fadeAt(vec2 p) {
  return 1.0 - mix(uSeaDim, uLandDim, landAt(p));
}
`;

// How the wind rises when the page opens, after LAND_AT.
const RISE = `
uniform float uIntro;
uniform vec2 uIntroFrom;
uniform int uIntroMode;

// How much the wind has risen at a point of the map, from 0 to 1: from the
// middle of the screen, or over the sea first then over the land, or the
// other way around.
float risenAt(vec2 p) {
  vec2 fromStart = vec2(across(p.x - uIntroFrom.x), p.y - uIntroFrom.y);
  float risen = uIntro * 1.6 - length(fromStart) * (uIntroMode == 0 ? 0.28 : 0.1);
  if (uIntroMode == 1) risen -= 2.4 * landAt(p);
  if (uIntroMode == 2) risen -= 2.4 * (1.0 - landAt(p));
  return smoothstep(0.0, 1.0, risen);
}
`;

const SHAPE_VS = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec4 iShape; // place in the cell, direction of the wind (0 for dots)
layout(location = 2) in vec4 iCell;  // cell, color index, size

uniform sampler2D uField;
uniform float uPixel;
uniform float uTime;
uniform float uMotion;
uniform float uTravel;
uniform float uPeriod;
uniform float uBack;
uniform float uEdge;
uniform vec3 uStill;
uniform vec3 uMoodColors[24];
${MAP}
${LAND_AT}
${RISE}

out vec2 vOffset;
out vec2 vHalf;
out vec2 vWorld;
flat out vec3 vColor;
out float vFade;

vec4 field(vec2 p) {
  return textureLod(uField, (p - uGrid.xy) / uGrid.zw, 0.0);
}

// Wind at a point of the map: 1 is 25 m/s.
vec2 wind(vec2 p) {
  return field(p).rg * 2.0 - 1.0;
}

vec2 direction(vec2 w) {
  return w / max(length(w), 1e-4);
}

// Clearing around the logo. At rest it is the same as on the back of the
// paper cards, where shapes too close to the logo are left out. In the wind,
// shapes shrink to nothing instead, to come and go without a jump.
float shrinkFactor(float d, float rest) {
  if (d < 0.0) return 0.0;
  if (d >= 0.16) return 1.0;
  float f = d / 0.16;
  float size = f * 0.8 + 0.2;
  return size * mix(smoothstep(0.05, 0.5, f), step(0.3, f), rest);
}

void main() {
  bool isDot = iShape.zw == vec2(0.0);
  vec2 home = iCell.xy + iShape.xy;

  // Around the cell held still, shapes are at their place on paper.
  vec2 fromStill = vec2(across(home.x - uStill.x - 0.5), home.y - uStill.y - 0.5);
  vec2 outside = max(abs(fromStill) - 0.5, 0.0);
  float held = uStill.z * (1.0 - smoothstep(0.03, 0.35, length(outside)));
  float live = uMotion * (1.0 - held);

  // The moment of the movement changes slowly across the map:
  // neighbours move together and do not run into each other.
  // On a map that wraps around, it is the same on both sides.
  float turns = floor(0.12 * uGrid.z + 0.5) / uGrid.z;
  float waves = 6.2831853 * floor(0.9 * uGrid.z / 6.2831853 + 0.5) / uGrid.z;
  float moment = home.x * (uWrap > 0.5 ? turns : 0.12) + home.y * 0.16
               + 0.2 * sin(home.x * (uWrap > 0.5 ? waves : 0.9) + 1.3) * sin(home.y * 0.7 - 0.4);
  float phase = fract(uTime / uPeriod + moment);
  // Pushed downwind by a gust, then drawn back.
  float gust = 1.0 - uBack;
  float along = phase < gust
    ? -0.5 * cos(3.14159 * phase / gust)
    : 0.5 * cos(3.14159 * (phase - gust) / uBack);
  float size = 1.0;

  // Carried along the wind, farther where it is stronger,
  // and less far where shapes would pile up, see travelRoom.
  vec4 homeField = field(home);
  vec2 homeWind = homeField.rg * 2.0 - 1.0;
  float travel = along * uTravel * (0.25 + 2.5 * length(homeWind)) * homeField.b * live;
  vec2 p = home;
  for (int i = 0; i < 4; i++) p += direction(wind(p)) * travel / 4.0;

  // Dashes turn with the wind.
  vec2 axis = vec2(1.0, 0.0);
  if (!isDot) {
    vec2 a = direction(homeWind);
    vec2 b = direction(wind(p));
    vec2 turn = vec2(dot(a, b), a.x * b.y - a.y * b.x);
    axis = normalize(vec2(iShape.z * turn.x - iShape.w * turn.y, iShape.z * turn.y + iShape.w * turn.x));
  }

  size *= risenAt(home);

  // A map that does not wrap around dissolves at its edge.
  if (uEdge > 0.0) {
    float away = pow(pow(abs(home.x), 4.0) + pow(abs(home.y), 4.0), 0.25);
    float wobble = 0.3 * sin(home.x * 1.7 + 1.0) * sin(home.y * 1.3 + 2.0)
                 + 0.15 * sin(home.x * 3.1 - home.y * 2.3);
    size *= smoothstep(0.0, 1.0, (uEdge + wobble - away) / 0.8);
  }

  // Over a revealed card, shapes make room for the logo.
  vec4 over = cellInfo(floor(p));
  float reveal = over.r * over.b;
  if (reveal > 0.0) {
    vec2 local = fract(p);
    vec2 c = vec2(0.5);
    vec2 ends = axis * iCell.w * 0.5;
    float rest = 1.0 - live;
    float clearing = isDot
      ? shrinkFactor(distance(local, c) - iCell.w - 0.1, rest)
      : shrinkFactor((distance(local + ends, c) + distance(local - ends, c)) * 0.5 - 0.1, rest);
    size *= mix(1.0, clearing, reveal);
  }

  float halfLength = isDot ? 0.0 : iCell.w * 0.5 * size;
  float radius = isDot ? iCell.w * 0.85 * size : 0.005 * size;
  vec2 reach = vec2(halfLength + radius + uPixel, radius + uPixel);
  vOffset = aCorner * reach;
  vHalf = vec2(halfLength, radius);
  vWorld = p + axis * vOffset.x + vec2(-axis.y, axis.x) * vOffset.y;
  int mood = int(cellInfo(iCell.xy).g * 255.0 + 0.5);
  vColor = uMoodColors[mood * 6 + (isDot ? 0 : 3) + int(iCell.z)];
  // The wind fades over land and over the sea, but not around the cell held
  // still, to match its card when the card comes out of the map or goes back.
  vFade = mix(fadeAt(p), 1.0, held);

  gl_Position = project(vWorld);
  if (size <= 0.001) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}
`;

const SHAPE_FS = `#version 300 es
precision highp float;
precision highp int;
uniform float uDim;
uniform vec2 uHidden;
uniform vec4 uGrid;
uniform float uWrap;
in vec2 vOffset;
in vec2 vHalf;
in vec2 vWorld;
flat in vec3 vColor;
in float vFade;
out vec4 outColor;

void main() {
  float d = length(vec2(max(abs(vOffset.x) - vHalf.x, 0.0), vOffset.y)) - vHalf.y;
  float alpha = clamp(0.5 - d / max(fwidth(d), 1e-6), 0.0, 1.0);

  vec2 here = floor(vWorld);
  if (uWrap > 0.5) here.x = mod(here.x - uGrid.x, uGrid.z) + uGrid.x;
  if (here == uHidden) alpha = 0.0;
  outColor = vec4(vColor, 1.0) * (alpha * uDim * vFade);
}
`;

// The land, as a slightly lighter background under the wind.
const LAND_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aCorner;
${MAP}
out vec2 vWorld;

void main() {
  vWorld = aCorner / uScale + uCenter;
  gl_Position = vec4(aCorner, 0.0, 1.0);
}
`;

const LAND_FS = `#version 300 es
precision highp float;
uniform sampler2D uLand;
uniform vec4 uGrid;
uniform float uWrap;
uniform float uEdge;
uniform float uIntro;
uniform vec3 uStill;
uniform vec3 uColor;
in vec2 vWorld;
out vec4 outColor;

void main() {
  vec2 place = (vWorld - uGrid.xy) / uGrid.zw;
  // The picture of the land is sharpened into a clean coast.
  float land = texture(uLand, vec2(place.x, 1.0 - place.y)).r;
  float blur = max(fwidth(land) * 0.7, 0.02);
  float amount = smoothstep(0.5 - blur, 0.5 + blur, land) * smoothstep(0.0, 1.0, uIntro * 0.8);

  if (uWrap < 0.5) {
    float away = pow(pow(abs(vWorld.x), 4.0) + pow(abs(vWorld.y), 4.0), 0.25);
    amount *= smoothstep(0.0, 1.0, (uEdge - away) / 0.8);
  }
  // The cell held still is like its card, which has no land.
  vec2 fromStill = vWorld - uStill.xy - 0.5;
  if (uWrap > 0.5) fromStill.x = mod(fromStill.x + uGrid.z * 0.5, uGrid.z) - uGrid.z * 0.5;
  float outside = length(max(abs(fromStill) - 0.5, 0.0));
  amount *= 1.0 - uStill.z * (1.0 - smoothstep(0.0, 0.25, outside));
  outColor = vec4(uColor, 1.0) * amount;
}
`;

const LOGO_VS = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec3 iCard;
uniform vec2 uHidden;
uniform float uDim;
uniform vec3 uStill;
${MAP}
${LAND_AT}
${RISE}
out vec2 vUV;
out float vVisibility;

void main() {
  // The logo rises with the wind around it.
  vec2 world = iCard.xy + 0.5 + aCorner * 0.15 * risenAt(iCard.xy + 0.5);
  vUV = vec2((aCorner.x * 0.5 + 0.5 + iCard.z) / 4.0, 0.5 - aCorner.y * 0.5);
  float reveal = cellInfo(iCard.xy).r;
  gl_Position = project(world);
  // The logo fades with the wind around it, see vFade of the shapes.
  float fade = mix(fadeAt(iCard.xy + 0.5), 1.0, iCard.xy == uStill.xy ? uStill.z : 0.0);
  vVisibility = iCard.xy == uHidden ? 0.0 : uDim * fade * smoothstep(0.5, 1.0, reveal);
}
`;

const LOGO_FS = `#version 300 es
precision highp float;
uniform sampler2D uAtlas;
in vec2 vUV;
in float vVisibility;
out vec4 outColor;

void main() {
  outColor = texture(uAtlas, vUV) * vVisibility;
}
`;

/**
 * Where the wind converges, shapes carried downwind would pile up.
 * Returns, for each point of the wind grid, by how much to shorten their
 * travel (0 to 1) so that they keep at least SPACING of their spacing.
 *
 * @param {Int8Array} wind  The wind grid of wind.bin.
 * @param layout  The layout of the map, from deck.json.
 * @param {number} travel  The travel setting of the wind.
 */
export function travelRoom(wind, layout, travel) {
  const SPACING = 0.6;
  const [nx, ny] = layout.field;
  const step = layout.width / nx;
  const column = (i) => (layout.wrap ? mod(i, nx) : clamp(i, 0, nx - 1));
  const at = (i, j) => clamp(j, 0, ny - 1) * nx + column(i);
  const sample = (channel, x, y) => {
    let fx = (x - layout.left) / step - 0.5;
    if (!layout.wrap) fx = clamp(fx, 0, nx - 1);
    const fy = clamp((y - layout.bottom) / step - 0.5, 0, ny - 1);
    const i = Math.floor(fx);
    const j = Math.floor(fy);
    const tx = fx - i;
    const ty = fy - j;
    const v = (a, b) => wind[at(a, b) * 2 + channel];
    return (v(i, j) * (1 - tx) + v(i + 1, j) * tx) * (1 - ty) + (v(i, j + 1) * (1 - tx) + v(i + 1, j + 1) * tx) * ty;
  };
  const windAt = (x, y) => [sample(0, x, y) / 127, sample(1, x, y) / 127];

  // How far a shape of each point of the grid is carried, at both ends of its travel.
  const carried = (room, side) => {
    const out = new Float32Array(nx * ny * 2);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const x0 = layout.left + (i + 0.5) * step;
        const y0 = layout.bottom + (j + 0.5) * step;
        let x = x0;
        let y = y0;
        const [u, v] = windAt(x, y);
        const length = side * 0.5 * travel * (0.25 + 2.5 * Math.hypot(u, v)) * room[at(i, j)];
        for (let k = 0; k < 4; k++) {
          const [a, b] = windAt(x, y);
          const speed = Math.max(Math.hypot(a, b), 1e-4);
          x += ((a / speed) * length) / 4;
          y += ((b / speed) * length) / 4;
        }
        out[at(i, j) * 2] = x - x0;
        out[at(i, j) * 2 + 1] = y - y0;
      }
    }
    return out;
  };
  // How much of their spacing the shapes around a point keep, in the
  // direction where they are the most squeezed.
  const spacing = (moved, i, j) => {
    // Change of the place of the shapes along x and along y of the grid.
    const d = (di, dj, c) => {
      const ahead = at(i + di, j + dj);
      const behind = at(i - di, j - dj);
      const span = (layout.wrap && di ? 2 : Math.abs(ahead - behind) / (di ? 1 : nx)) || 1;
      return (moved[ahead * 2 + c] - moved[behind * 2 + c]) / (span * step);
    };
    const [xx, yx, xy, yy] = [1 + d(1, 0, 0), d(1, 0, 1), d(0, 1, 0), 1 + d(0, 1, 1)];
    const sum = xx * xx + yx * yx + xy * xy + yy * yy;
    const det = xx * yy - xy * yx;
    return Math.sqrt(Math.max(0, (sum - Math.sqrt(Math.max(0, sum * sum - 4 * det * det))) / 2));
  };
  const blur = (values) => {
    const out = new Float32Array(nx * ny);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        let sum = 0;
        for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) sum += values[at(i + a, j + b)];
        out[at(i, j)] = sum / 9;
      }
    }
    return out;
  };

  let room = new Float32Array(nx * ny).fill(1);
  for (let pass = 0; pass < 8; pass++) {
    const ends = [carried(room, 1), carried(room, -1)];
    const wanted = new Float32Array(nx * ny);
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const kept = Math.min(spacing(ends[0], i, j), spacing(ends[1], i, j));
        wanted[at(i, j)] = room[at(i, j)] * (kept < SPACING ? (1 - SPACING) / (1 - kept) : 1);
      }
    }
    // Shorten the travel around too: a sudden change would squeeze shapes as well.
    const around = blur(blur(wanted));
    room = wanted.map((value, k) => Math.min(value, around[k]));
  }
  return room;
}

// Floats per shape in the buffers of the GPU.
const FLOATS = 8;
// Floats per shape in deck.shapes, see data.js.
const STRIDE = 9;

export class Wind {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param deck  The result of loadDeck().
   */
  constructor(canvas, deck) {
    this.canvas = canvas;
    this.deck = deck;
    this.reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

    /** How the wind moves. */
    this.settings = {
      travel: 0.24, // cells travelled downwind, in a moderate wind
      period: 16, // seconds between two gusts
      back: 0.5, // part of that time spent coming back
    };

    this.width = 1;
    this.height = 1;
    this.hidden = null;
    this.dim = 1;
    this.dimTarget = 1;
    this.still = { cell: null, amount: 0, target: 0 };
    /** Whether the wind is paused: its shapes then settle at their place on paper. */
    this.paused = false;
    this.motion = 1;
    /**
     * How the land shows: fill, the color of the ground under the wind or
     * null, and how much the wind fades over land and over the sea, from 0
     * to 1. The fill needs the land, see setLand, and the others the
     * picture of the land, see setLandMask.
     */
    this.look = { fill: null, dimLand: 0, dimSea: 0 };
    this.landTexture = null;
    this.landMask = null;

    /** Called with a cell when it is tapped. */
    this.onTap = () => {};
    /** Whether the user can move the map. */
    this.interactive = true;

    this.velocity = [0, 0];
    // How far the wheel went on zooming out of a map that could not, see wheelZoom.
    this.beyond = 0;
    this.flight = null;
    this.reveals = [];
    this.startTime = performance.now();
    this.time = 0;
    this.introStart = null;
    this.introMode = "rise";
    this.lastFrame = this.startTime;

    // One pixel per cell. Red: how much the cell is revealed. Green: its mood.
    // Blue: whether it has a card.
    this.cellData = new Uint8Array(deck.cells.length * 4);
    deck.cells.forEach((cell, i) => {
      this.cellData[i * 4 + 1] = cell.mood;
      this.cellData[i * 4 + 2] = cell.card ? 255 : 0;
    });

    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
    if (!gl) throw new Error("WebGL 2 is not available");
    this.gl = gl;
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    this.corners = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.corners);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

    this.layout = deck.layout;
    // The point of the map in the middle of the screen.
    this.center = [0, 0];
    this.zoom = 100; // CSS pixels per cell
    this.introFrom = [0, 0];
    this.setupShapes();
    this.setupTextures();
    this.setupLogos();
    this.loadLogos();
    this.setupGestures();

    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    this.zoom = this.defaultZoom();
    this.clampView();

    const frame = (now) => {
      this.update(now);
      this.render(now);
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
  }

  // ---- Setup

  setupShapes() {
    const { gl, deck } = this;
    this.shapeProgram = compile(gl, SHAPE_VS, SHAPE_FS);

    this.corners = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.corners);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

    // Dashes and dots are in two buffers, to draw the dots over the dashes.
    const s = deck.shapes;
    const total = s.length / STRIDE;
    let dotCount = 0;
    for (let i = 0; i < total; i++) if (s[i * STRIDE + 8] > 0) dotCount++;
    const buffers = [new Float32Array((total - dotCount) * FLOATS), new Float32Array(dotCount * FLOATS)];
    const filled = [0, 0];
    // For each cell, where its dashes and its dots start and end in their buffer.
    this.ranges = deck.cells.map((cell) => {
      const starts = [...filled];
      for (let i = cell.start; i < cell.start + cell.count; i++) {
        const o = i * STRIDE;
        const radius = s[o + 8];
        const kind = radius > 0 ? 1 : 0;
        const out = buffers[kind];
        const b = filled[kind]++ * FLOATS;
        const dx = s[o] - s[o + 2];
        const dy = s[o + 1] - s[o + 3];
        const length = Math.hypot(dx, dy);
        out[b] = (s[o] + s[o + 2]) / 2;
        out[b + 1] = (s[o + 1] + s[o + 3]) / 2;
        out[b + 2] = kind ? 0 : dx / length;
        out[b + 3] = kind ? 0 : dy / length;
        out[b + 4] = cell.x;
        out[b + 5] = cell.y;
        out[b + 6] = s[o + 6] % 3;
        out[b + 7] = kind ? radius : length;
      }
      return { starts, ends: [...filled] };
    });

    this.shapeVao = gl.createVertexArray();
    gl.bindVertexArray(this.shapeVao);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    for (const location of [1, 2]) {
      gl.enableVertexAttribArray(location);
      gl.vertexAttribDivisor(location, 1);
    }
    this.shapeBuffers = buffers.map((data) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      return buffer;
    });

    const u = this.shapeProgram.uniforms;
    const palettes = deck.moods.flatMap((m) => [...m.dots, ...m.lines]).flatMap(hexToRgb);
    gl.useProgram(this.shapeProgram.program);
    gl.uniform3fv(u.uMoodColors, new Float32Array(palettes));
    gl.uniform1i(u.uField, 0);
    gl.uniform1i(u.uCells, 1);
  }

  setupTextures() {
    const { gl, deck, layout } = this;
    const [nx, ny] = layout.field;

    // Red and green: the wind. Blue: the room to travel.
    const room = travelRoom(deck.wind, layout, this.settings.travel);
    const field = new Uint8Array(nx * ny * 3);
    for (let i = 0; i < nx * ny; i++) {
      field[i * 3] = Math.round(((deck.wind[i * 2] + 127) / 254) * 255);
      field[i * 3 + 1] = Math.round(((deck.wind[i * 2 + 1] + 127) / 254) * 255);
      field[i * 3 + 2] = Math.round(room[i] * 255);
    }
    this.fieldTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.fieldTexture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB8, nx, ny, 0, gl.RGB, gl.UNSIGNED_BYTE, field);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, layout.wrap ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    // One pixel per cell, see cellInfo in the shaders.
    this.cellTexture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.cellTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    this.uploadCells();
  }

  uploadCells() {
    const { gl, layout } = this;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.cellTexture);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA8, layout.width, layout.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, this.cellData,
    );
  }

  setupLogos() {
    const { gl, deck } = this;
    this.logoProgram = compile(gl, LOGO_VS, LOGO_FS);
    gl.useProgram(this.logoProgram.program);
    gl.uniform1i(this.logoProgram.uniforms.uAtlas, 2);
    gl.uniform1i(this.logoProgram.uniforms.uCells, 1);

    this.logoVao = gl.createVertexArray();
    gl.bindVertexArray(this.logoVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.corners);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    const cards = new Float32Array(deck.cards.flatMap((c) => [c.x, c.y, c.mood]));
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, cards, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.bindVertexArray(null);
  }

  /** The logos of the moods side by side, in texture 2 once they are loaded. */
  loadLogos() {
    const { gl, deck } = this;
    this.logoAtlas = null;
    this.logos = Promise.all(deck.moods.map((mood) => loadImage(logoUrl(mood))));
    this.logos.then((images) => {
      const atlas = document.createElement("canvas");
      atlas.width = LOGO_ATLAS_SIZE * images.length;
      atlas.height = LOGO_ATLAS_SIZE;
      const ctx = atlas.getContext("2d");
      images.forEach((image, i) => {
        ctx.drawImage(image, i * LOGO_ATLAS_SIZE, 0, LOGO_ATLAS_SIZE, LOGO_ATLAS_SIZE);
      });

      this.logoAtlas = gl.createTexture();
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.logoAtlas);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, atlas);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    });
  }

  setupGestures() {
    const canvas = this.canvas;
    const pointers = new Map();
    let moved = 0;
    let multiTouch = false;
    let lastMove = 0;

    const position = (e) => {
      const rect = canvas.getBoundingClientRect();
      return [e.clientX - rect.left, e.clientY - rect.top];
    };
    const pinch = () => {
      const [a, b] = [...pointers.values()];
      return {
        distance: Math.hypot(a[0] - b[0], a[1] - b[1]),
        middle: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2],
      };
    };

    canvas.addEventListener("pointerdown", (e) => {
      if (!this.interactive) return;
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, position(e));
      this.velocity = [0, 0];
      this.stopFlight();
      if (pointers.size === 1) {
        moved = 0;
        multiTouch = false;
      } else {
        multiTouch = true;
      }
    });

    canvas.addEventListener("pointermove", (e) => {
      const previous = pointers.get(e.pointerId);
      if (!previous) return;
      const current = position(e);
      if (pointers.size === 1) {
        const dx = current[0] - previous[0];
        const dy = current[1] - previous[1];
        moved += Math.hypot(dx, dy);
        this.drag(dx, dy);

        const now = performance.now();
        const dt = Math.max(now - lastMove, 1) / 1000;
        lastMove = now;
        this.velocity[0] += (dx / dt - this.velocity[0]) * 0.5;
        this.velocity[1] += (dy / dt - this.velocity[1]) * 0.5;
        pointers.set(e.pointerId, current);
      } else if (pointers.size === 2) {
        const before = pinch();
        pointers.set(e.pointerId, current);
        const after = pinch();
        this.drag(after.middle[0] - before.middle[0], after.middle[1] - before.middle[1]);
        if (before.distance > 0) this.zoomAt(...after.middle, after.distance / before.distance);
      }
      this.clampView();
    });

    const release = (e) => {
      if (!pointers.has(e.pointerId)) return;
      const at = pointers.get(e.pointerId);
      pointers.delete(e.pointerId);
      if (e.type === "pointerup" && !multiTouch && moved < 8) {
        this.velocity = [0, 0];
        const cell = this.cellAtScreen(...at);
        if (cell) this.onTap(cell);
      } else if (performance.now() - lastMove > 80 || pointers.size > 0) {
        this.velocity = [0, 0];
      }
    };
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (!this.interactive) return;
        this.stopFlight();
        const speed = e.ctrlKey ? 0.01 : 0.0018;
        const delta = e.deltaMode === 1 ? e.deltaY * 30 : e.deltaY;
        this.wheelZoom(...position(e), Math.exp(-delta * speed));
        this.clampView();
      },
      { passive: false },
    );
  }

  resize() {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    this.width = this.canvas.clientWidth || 1;
    this.height = this.canvas.clientHeight || 1;
    this.canvas.width = Math.round(this.width * dpr);
    this.canvas.height = Math.round(this.height * dpr);
    this.clampView();
  }

  /**
   * Give the picture of the land, for the wind to fade over it or to rise
   * over the sea first. Its coasts are soft.
   * @param {HTMLImageElement} image  land.png, see export_web.py.
   */
  setLandMask(image) {
    const { gl, layout } = this;
    if (this.landMask) return;
    for (const { program, uniforms } of [this.shapeProgram, this.logoProgram]) {
      gl.useProgram(program);
      gl.uniform1i(uniforms.uLandMask, 3);
    }
    this.landMask = gl.createTexture();
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.landMask);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, image);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.BROWSER_DEFAULT_WEBGL);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, layout.wrap ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  /**
   * Give the land of the Earth, to fill it with a sharp coast.
   * @param {number[][]} outlines  The "land" of land.json, see export_web.py.
   */
  setLand(outlines) {
    const { gl, layout } = this;
    if (this.landTexture) return;
    const width = Math.min(LAND_SIZE, gl.getParameter(gl.MAX_TEXTURE_SIZE));
    const scale = width / layout.width;
    const picture = document.createElement("canvas");
    picture.width = width;
    picture.height = Math.round(layout.height * scale);
    const ctx = picture.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, picture.width, picture.height);
    // Lakes are outlines inside the outline of the land around them.
    ctx.beginPath();
    for (const outline of outlines) {
      for (let i = 0; i < outline.length; i += 2) {
        const x = (outline[i] - layout.left) * scale;
        const y = (layout.bottom + layout.height - outline[i + 1]) * scale;
        if (i) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
      }
      ctx.closePath();
    }
    ctx.fillStyle = "white";
    ctx.fill("evenodd");

    this.landProgram = compile(gl, LAND_VS, LAND_FS);
    gl.useProgram(this.landProgram.program);
    gl.uniform1i(this.landProgram.uniforms.uLand, 4);

    this.landTexture = gl.createTexture();
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this.landTexture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, picture);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, layout.wrap ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  // ---- View

  /** Size of a cell when the page opens, in CSS pixels. */
  defaultZoom() {
    // A map of the whole Earth fills the screen from pole to pole.
    if (this.layout.wrap) return this.height / this.layout.height;
    return clamp(Math.max(this.width, this.height) / 5.5, 150, 300);
  }

  zoomLimits() {
    // From as far as dots and dashes still look like the ones of the cards,
    // to a single card.
    const smallest = Math.min(this.width, this.height);
    const closest = smallest * 0.9;
    if (this.layout.wrap) return [Math.min(this.defaultZoom(), closest), closest];
    return [Math.max(smallest / 13, 64), closest];
  }

  clampView() {
    const [min, max] = this.zoomLimits();
    this.zoom = clamp(this.zoom, min, max);
    const halfW = this.width / 2 / this.zoom;
    const halfH = this.height / 2 / this.zoom;
    if (this.layout.wrap) {
      // Around the Earth without end, and never beyond the poles.
      const middle = this.layout.bottom + this.layout.height / 2;
      const limit = Math.max(0, this.layout.height / 2 - halfH);
      this.center[1] = clamp(this.center[1], middle - limit, middle + limit);
    } else {
      // The edge of the wind only shows when the whole wind fits on screen.
      const filled = EDGE - 0.9;
      const limitX = Math.max(0, filled - halfW);
      const limitY = Math.max(0, filled - halfH);
      this.center[0] = clamp(this.center[0], -limitX, limitX);
      this.center[1] = clamp(this.center[1], -limitY, limitY);
    }
  }

  /** Move the map by a number of CSS pixels. */
  drag(dx, dy) {
    this.center[0] -= dx / this.zoom;
    this.center[1] += dy / this.zoom;
  }

  zoomAt(sx, sy, factor) {
    const [min, max] = this.zoomLimits();
    const zoom = clamp(this.zoom * factor, min, max);
    const [wx, wy] = this.toWorld(sx, sy);
    this.zoom = zoom;
    this.center[0] = wx - (sx - this.width / 2) / zoom;
    this.center[1] = wy + (sy - this.height / 2) / zoom;
  }

  /**
   * Zoom with the wheel. A map that goes around the Earth cannot zoom out
   * further than from pole to pole: going on does nothing at first, then
   * slides the map sideways. Zooming back in first takes back what did nothing.
   */
  wheelZoom(sx, sy, factor) {
    let change = Math.log(factor);
    if (this.layout.wrap && change < 0) {
      const [min] = this.zoomLimits();
      const beyond = Math.max(0, -change - Math.log(this.zoom / min));
      change += beyond;
      this.beyond += beyond;
      const slide = Math.max(0, this.beyond - ZOOM_SLACK);
      this.beyond -= slide;
      // The velocity fades, see update: this slides by SLIDE screens per unit of zoom.
      this.velocity[0] -= slide * SLIDE * this.width * FRICTION;
    } else if (change > 0) {
      const back = Math.min(this.beyond, change);
      this.beyond -= back;
      change -= back;
    }
    if (change) this.zoomAt(sx, sy, Math.exp(change));
  }

  /** The point of the map at a point of the screen. */
  toWorld(sx, sy) {
    return [
      this.center[0] + (sx - this.width / 2) / this.zoom,
      this.center[1] - (sy - this.height / 2) / this.zoom,
    ];
  }

  cellAtScreen(sx, sy) {
    const [x, y] = this.toWorld(sx, sy);
    return this.deck.cellAt(Math.floor(x), Math.floor(y));
  }

  /**
   * Where a point of the map is on screen, in CSS pixels.
   * @param {number} shift  On a map that wraps around, which copy of the map.
   */
  toScreen(x, y, shift = 0) {
    return [
      this.width / 2 + (x + shift - this.center[0]) * this.zoom,
      this.height / 2 - (y - this.center[1]) * this.zoom,
      true,
    ];
  }

  /** The copies of a map that wraps around that are on screen. */
  shifts() {
    if (!this.layout.wrap) return [0];
    const { left, width } = this.layout;
    const halfW = this.width / 2 / this.zoom + 0.6;
    const first = Math.floor((this.center[0] - halfW - left) / width);
    const last = Math.floor((this.center[0] + halfW - left) / width);
    return Array.from({ length: last - first + 1 }, (_, i) => (first + i) * width);
  }

  /** Place of a cell on the screen, in CSS pixels relative to the canvas. */
  cellRect(cell) {
    let x = cell.x;
    if (this.layout.wrap) x += this.layout.width * Math.round((this.center[0] - x - 0.5) / this.layout.width);
    return {
      left: this.width / 2 + (x - this.center[0]) * this.zoom,
      top: this.height / 2 - (cell.y + 1 - this.center[1]) * this.zoom,
      width: this.zoom,
      height: this.zoom,
    };
  }

  /** Whether the view has to come closer to a card before opening it. */
  far() {
    return this.zoom < this.defaultZoom() * 0.6;
  }

  /** The current view, to come back to it with flyTo. */
  view() {
    return { center: [...this.center], zoom: this.zoom };
  }

  /**
   * Move the view to bring a cell as close as possible to a point of the
   * screen, close enough for a card of a size in CSS pixels to come out of it.
   */
  flyToCell(cell, { screenX, screenY, size, duration = null }) {
    const zoom = Math.max(this.zoom, Math.min(this.defaultZoom(), size));
    let x = cell.x + 0.5;
    if (this.layout.wrap) x += this.layout.width * Math.round((this.center[0] - x) / this.layout.width);
    const center = [x - (screenX - this.width / 2) / zoom, cell.y + 0.5 + (screenY - this.height / 2) / zoom];
    return this.flyTo({ center, zoom }, duration);
  }

  /** Move to a view. */
  flyTo({ center, zoom }, duration = null) {
    // Where the view will be allowed to stay.
    const current = [this.center, this.zoom];
    [this.center, this.zoom] = [[...center], zoom];
    this.clampView();
    [center, zoom] = [this.center, this.zoom];
    [this.center, this.zoom] = current;

    const from = { center: [...this.center], zoom: this.zoom };
    const distance = Math.hypot(center[0] - from.center[0], center[1] - from.center[1]);
    const zoomChange = Math.abs(Math.log(zoom / from.zoom));
    duration ??= clamp(350 + distance * 90 + zoomChange * 400, 0, 1300);
    return this.fly(duration, distance + zoomChange, (e) => {
      this.center[0] = from.center[0] + (center[0] - from.center[0]) * e;
      this.center[1] = from.center[1] + (center[1] - from.center[1]) * e;
      this.zoom = from.zoom * (zoom / from.zoom) ** e;
    });
  }

  /**
   * Let the wind rise, in one of the ways of INTROS: from the middle of the
   * screen, over the sea first, over the land first, or after the coasts
   * are drawn. All but the first need the land, see setLand.
   */
  intro(mode = "rise") {
    this.introStart = performance.now();
    this.introMode = mode in INTROS ? mode : "rise";
    this.introFrom = [...this.center];
  }

  /** Seconds since the wind started to rise, or null before. */
  introTime(now = performance.now()) {
    if (this.introStart === null) return null;
    return this.reducedMotion.matches ? 100 : (now - this.introStart) / 1000;
  }

  // ---- Flights

  /**
   * Call step with a progress from 0 to 1 during some time. Resolves at the
   * end, or when the user moves the view.
   */
  fly(duration, amount, step) {
    this.stopFlight();
    this.velocity = [0, 0];
    return new Promise((resolve) => {
      if (duration === 0 || amount < 1e-3 || this.reducedMotion.matches) {
        step(1);
        resolve();
        return;
      }
      this.flight = { start: performance.now(), duration, step, resolve };
    });
  }

  /** Leave the view where it is. Whoever waits for the flight goes on. */
  stopFlight() {
    this.flight?.resolve();
    this.flight = null;
  }

  setDim(dim) {
    this.dimTarget = dim;
  }

  // ---- Cells

  /**
   * Bring the shapes of a cell to their place on paper and keep them there,
   * or with null, let the wind carry them again.
   */
  holdStill(cell) {
    if (cell) this.still.cell = cell;
    this.still.target = cell ? 1 : 0;
  }

  /** Whether a cell is held still, with its card revealed. */
  atRest(cell) {
    return this.still.cell === cell && this.still.amount === 1 && this.revealed(cell) === 1;
  }

  revealed(cell) {
    return this.cellData[this.deck.cells.indexOf(cell) * 4] / 255;
  }

  /** Reveal or cover cells. Resolves when the cells have settled. */
  setRevealed(cells, revealed, { duration = 700 } = {}) {
    if (this.reducedMotion.matches) duration = 0;
    const target = revealed ? 1 : 0;
    const start = performance.now();
    return Promise.all(
      cells.map((cell) => {
        const index = this.deck.cells.indexOf(cell);
        for (const r of this.reveals) if (r.index === index) r.resolve();
        this.reveals = this.reveals.filter((r) => r.index !== index);
        if (duration === 0) {
          this.cellData[index * 4] = target * 255;
          this.cellsChanged = true;
          return null;
        }
        return new Promise((resolve) => {
          this.reveals.push({ index, from: this.cellData[index * 4] / 255, target, start, duration, resolve });
        });
      }),
    );
  }

  // ---- Frame

  update(now) {
    const dt = Math.min((now - this.lastFrame) / 1000, 0.1);
    this.lastFrame = now;
    this.time = (now - this.startTime) / 1000;

    if (this.flight) {
      const f = this.flight;
      const t = clamp((now - f.start) / f.duration, 0, 1);
      f.step(easeInOut(t));
      if (t === 1) {
        this.flight = null;
        f.resolve();
      }
    } else if (this.velocity[0] || this.velocity[1]) {
      this.drag(this.velocity[0] * dt, this.velocity[1] * dt);
      const decay = Math.exp(-dt * FRICTION);
      this.velocity[0] *= decay;
      this.velocity[1] *= decay;
      if (Math.hypot(...this.velocity) < 2) this.velocity = [0, 0];
      this.clampView();
    }

    for (const r of this.reveals) {
      const t = clamp((now - r.start) / r.duration, 0, 1);
      this.cellData[r.index * 4] = Math.round((r.from + (r.target - r.from) * easeInOut(t)) * 255);
      this.cellsChanged = true;
      if (t === 1) r.resolve();
    }
    this.reveals = this.reveals.filter((r) => now - r.start < r.duration);
    if (this.cellsChanged) {
      this.uploadCells();
      this.cellsChanged = false;
    }

    this.dim += (this.dimTarget - this.dim) * (1 - Math.exp(-dt * 7));
    // Held still within the time it takes to reveal a card, released slowly.
    const step = this.still.target ? dt / 0.6 : -dt / 2.5;
    this.still.amount = clamp(this.still.amount + step, 0, 1);
    this.motion = clamp(this.motion + (this.paused ? -dt : dt) / PAUSE_TIME, 0, 1);
  }

  render(now) {
    const { gl, deck, layout, settings } = this;
    const dpr = this.canvas.width / this.width;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    const [r, g, b] = hexToRgb(deck.background);
    gl.clearColor(r, g, b, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.fieldTexture);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.cellTexture);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, this.landMask);
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D, this.landTexture);

    const motionless = this.reducedMotion.matches;
    const hidden = this.hidden ? [this.hidden.x, this.hidden.y] : [99, 99];
    const intro = (this.introTime(now) ?? 0) - (motionless ? 0 : INTROS[this.introMode]);
    const held = this.still.cell;
    // Size of a pixel of the screen on the map.
    const pixel = 1 / (this.zoom * dpr);
    const setMap = ({ uniforms: u }) => {
      gl.uniform4f(u.uGrid, layout.left, layout.bottom, layout.width, layout.height);
      gl.uniform1f(u.uWrap, layout.wrap ? 1 : 0);
      gl.uniform2fv(u.uCenter, this.center);
      gl.uniform2f(u.uScale, (2 * this.zoom) / this.width, (2 * this.zoom) / this.height);
      gl.uniform2fv(u.uHidden, hidden);
      gl.uniform1f(u.uDim, this.dim);
    };
    const setLook = ({ uniforms: u }) => {
      gl.uniform1f(u.uHasLand, this.landMask ? 1 : 0);
      gl.uniform1f(u.uLandDim, this.landMask ? dimLand : 0);
      gl.uniform1f(u.uSeaDim, this.landMask ? dimSea : 0);
      gl.uniform1f(u.uIntro, intro);
      gl.uniform2fv(u.uIntroFrom, this.introFrom);
      gl.uniform1i(u.uIntroMode, ["sea", "land"].indexOf(this.introMode) + 1);
    };

    const still = held ? [held.x, held.y, easeInOut(this.still.amount)] : [99, 99, 0];

    const { fill, dimLand, dimSea } = this.look;
    if (this.landTexture && fill) {
      const land = this.landProgram.uniforms;
      gl.useProgram(this.landProgram.program);
      setMap(this.landProgram);
      gl.uniform3fv(land.uStill, still);
      gl.uniform1f(land.uEdge, EDGE);
      gl.uniform1f(land.uIntro, intro);
      gl.uniform3fv(land.uColor, hexToRgb(fill));
      gl.bindVertexArray(this.logoVao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }

    const u = this.shapeProgram.uniforms;
    gl.useProgram(this.shapeProgram.program);
    setMap(this.shapeProgram);
    gl.uniform3fv(u.uStill, still);
    gl.uniform1f(u.uEdge, layout.wrap ? 0 : EDGE);
    gl.uniform1f(u.uPixel, pixel);
    gl.uniform1f(u.uTime, this.time);
    gl.uniform1f(u.uMotion, motionless ? 0 : easeInOut(this.motion));
    setLook(this.shapeProgram);
    gl.uniform1f(u.uTravel, settings.travel);
    gl.uniform1f(u.uPeriod, settings.period);
    gl.uniform1f(u.uBack, settings.back);
    gl.bindVertexArray(this.shapeVao);

    // One draw call per visible row of cells. The margin is for the shapes
    // carried out of their cell.
    const margin = 0.6;
    const halfW = this.width / 2 / this.zoom + margin;
    const halfH = this.height / 2 / this.zoom + margin;
    const right = layout.left + layout.width - 1;
    const top = layout.bottom + layout.height - 1;
    const y0 = clamp(Math.floor(this.center[1] - halfH), layout.bottom, top);
    const y1 = clamp(Math.floor(this.center[1] + halfH), layout.bottom, top);
    const bytes = FLOATS * 4;
    const shifts = this.shifts();
    for (const shift of shifts) {
      const x0 = clamp(Math.floor(this.center[0] - shift - halfW), layout.left, right);
      const x1 = clamp(Math.floor(this.center[0] - shift + halfW), layout.left, right);
      gl.uniform1f(u.uShift, shift);
      for (const kind of [0, 1]) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.shapeBuffers[kind]);
        for (let y = y0; y <= y1; y++) {
          const row = (y - layout.bottom) * layout.width - layout.left;
          const first = this.ranges[row + x0].starts[kind];
          const last = this.ranges[row + x1].ends[kind];
          const offset = first * bytes;
          gl.vertexAttribPointer(1, 4, gl.FLOAT, false, bytes, offset);
          gl.vertexAttribPointer(2, 4, gl.FLOAT, false, bytes, offset + 16);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, last - first);
        }
      }
    }

    if (this.logoAtlas) {
      gl.useProgram(this.logoProgram.program);
      setMap(this.logoProgram);
      setLook(this.logoProgram);
      gl.uniform3fv(this.logoProgram.uniforms.uStill, still);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.logoAtlas);
      gl.bindVertexArray(this.logoVao);
      for (const shift of shifts) {
        gl.uniform1f(this.logoProgram.uniforms.uShift, shift);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, deck.cards.length);
      }
    }
    gl.bindVertexArray(null);
  }
}
