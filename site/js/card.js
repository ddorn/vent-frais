// Draws the two sides of a card on a 2D canvas, following card_draw.py
// and cards.py: same text layout, same clearing around the logo and the text.

import { cardShapes } from "./data.js";

const CANVAS = 500;
const FONT = '"Arbutus Slab"';
const FONT_SIZE = 30;
const BIG_FONT_SIZE = 45;
const TOP_MARGIN = 100;
const MARGIN = 50;
const LINE_WIDTH = 5;
const SHRINK = 0.85;
const LOGO_RADIUS = 0.1;
const TEXT_DEADZONE = 15;
// Metrics of Arbutus Slab, relative to the font size.
const ASCENT = 2010 / 2048;
const LINE_HEIGHT = 2560 / 2048;
const NEW_LINE = "\n";

/** How much a shape at distance d (in card sides) of a protected zone shrinks. */
function shrinkFactor(d) {
  if (d < 0) return 0;
  const reach = 2 * LOGO_RADIUS * 0.8;
  if (d >= reach) return 1;
  const f = d / reach;
  return f > 0.3 ? f * 0.8 + 0.2 : 0;
}

function distToRect(x, y, rect) {
  const nx = Math.min(Math.max(x, rect.left), rect.left + rect.width);
  const ny = Math.min(Math.max(y, rect.top), rect.top + rect.height);
  return Math.hypot(x - nx, y - ny);
}

/**
 * Wrap and center the text of a card.
 * <big> starts a line in a bigger font, until the next new line.
 */
export function layoutText(ctx, text) {
  const setFont = (big) => {
    ctx.font = `${big ? BIG_FONT_SIZE : FONT_SIZE}px ${FONT}`;
  };
  const width = (words, big) => {
    setFont(big);
    return ctx.measureText(words.join(" ")).width;
  };

  const words = text
    .replaceAll("<big>", " <big> ")
    .trim()
    .replaceAll("\n", ` ${NEW_LINE} `)
    .split(/[ \t]+/)
    .filter(Boolean);
  const maxWidth = CANVAS - 2 * MARGIN;

  const lines = [];
  let big = false;
  let nextBig = false;
  while (words.length) {
    const line = [];
    let fits = true;
    while (words.length) {
      if (words[0] === NEW_LINE) {
        words.shift();
        nextBig = false;
        break;
      }
      if (words[0] === "<big>") {
        nextBig = true;
        if (line.length) break;
        big = true;
        words.shift();
        continue;
      }
      line.push(words.shift());
      if (width(line, big) >= maxWidth) {
        fits = false;
        break;
      }
    }
    if (!fits && line.length > 1) words.unshift(line.pop());
    lines.push({ text: line.join(" "), big });
    big = nextBig;
  }

  let y = TOP_MARGIN;
  const laidOut = [];
  for (const line of lines) {
    const size = line.big ? BIG_FONT_SIZE : FONT_SIZE;
    const height = Math.round(size * LINE_HEIGHT);
    const w = width([line.text], line.big);
    if (w > 0) {
      laidOut.push({
        text: line.text,
        size,
        left: CANVAS / 2 - w / 2,
        top: y,
        width: w,
        height,
        baseline: y + Math.round(size * ASCENT),
      });
    }
    y += height;
  }
  return laidOut;
}

/**
 * Draw one side of the card of a cell.
 * The question side is mirrored, like the paper cards, so that the shapes
 * are at the same place on both sides.
 */
export function drawSide(canvas, deck, cell, { text = null, logo = null }) {
  const ctx = canvas.getContext("2d");
  const isFace = text !== null;
  const palettes = deck.moods.map((mood) => [...mood.dots, ...mood.lines]);

  ctx.setTransform(canvas.width / CANVAS, 0, 0, canvas.height / CANVAS, 0, 0);
  ctx.fillStyle = deck.background;
  ctx.fillRect(0, 0, CANVAS, CANVAS);

  const lines = isFace ? layoutText(ctx, text) : [];
  const faceShrink = (px, py) => {
    let factor = 1;
    for (const rect of lines) {
      const d = distToRect(px, py, rect) + TEXT_DEADZONE;
      factor = Math.min(factor, shrinkFactor(d / CANVAS));
    }
    return factor;
  };

  ctx.lineCap = "round";
  const s = cardShapes(deck, cell);
  for (let o = 0; o < s.length; o += 7) {
    let x1 = s[o];
    let x2 = s[o + 2];
    const y1 = s[o + 1];
    const y2 = s[o + 3];
    const r = s[o + 4];
    if (isFace) {
      x1 = 1 - x1;
      x2 = 1 - x2;
    }
    const mx = (x1 + x2) / 2;
    const my = (y1 + y2) / 2;
    const color = palettes[s[o + 6]][s[o + 5]];

    if (r > 0) {
      const factor = isFace
        ? faceShrink(mx * CANVAS, CANVAS - my * CANVAS)
        : shrinkFactor(Math.hypot(mx - 0.5, my - 0.5) - r - LOGO_RADIUS);
      if (factor <= 0) continue;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(mx * CANVAS, CANVAS - my * CANVAS, r * CANVAS * SHRINK * factor, 0, 2 * Math.PI);
      ctx.fill();
    } else {
      const factor = isFace
        ? faceShrink(mx * CANVAS, CANVAS - my * CANVAS)
        : shrinkFactor(
            (Math.hypot(x1 - 0.5, y1 - 0.5) + Math.hypot(x2 - 0.5, y2 - 0.5)) / 2 - LOGO_RADIUS,
          );
      if (factor <= 0) continue;
      ctx.strokeStyle = color;
      ctx.lineWidth = LINE_WIDTH * factor;
      ctx.beginPath();
      ctx.moveTo((mx + (x1 - mx) * factor) * CANVAS, CANVAS - (my + (y1 - my) * factor) * CANVAS);
      ctx.lineTo((mx + (x2 - mx) * factor) * CANVAS, CANVAS - (my + (y2 - my) * factor) * CANVAS);
      ctx.stroke();
    }
  }

  if (isFace) {
    ctx.fillStyle = "white";
    ctx.textBaseline = "alphabetic";
    for (const line of lines) {
      ctx.font = `${line.size}px ${FONT}`;
      ctx.fillText(line.text, line.left, line.baseline);
    }
  } else if (logo) {
    ctx.drawImage(logo, 175, 175, 150, 150);
  }
}
