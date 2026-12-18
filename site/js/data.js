// Loads the deck and decodes shapes.bin (format described in export_web.py).

export const COORD_MARGIN = 0.125;
export const R_MAX = 0.064;
// Floats per shape: x1, y1, x2, y2 (relative to the cell), cell x, cell y,
// color index (0-2 dots, 3-5 dashes), mood of the cell, radius (0 for dashes).
export const STRIDE = 9;

/**
 * @param {string} directory  Where the files written by export_web.py are.
 */
export async function loadDeck(directory) {
  const load = async (file, kind) => {
    const response = await fetch(`${directory}/${file}`);
    if (!response.ok) throw new Error(`${file}: ${response.status}`);
    return response[kind]();
  };
  const [deck, buffer, wind] = await Promise.all([
    load("deck.json", "json"),
    load("shapes.bin", "arrayBuffer"),
    load("wind.bin", "arrayBuffer"),
  ]);
  const { left, bottom, width, height, wrap } = deck.layout;

  const cardAt = new Map(deck.cards.map((c) => [`${c.x},${c.y}`, c]));

  const view = new DataView(buffer);
  const cellCount = view.getUint32(0, true);
  const cells = [];
  let total = 0;
  for (let i = 0; i < cellCount; i++) {
    const o = 4 + i * 4;
    const x = view.getInt8(o);
    const y = view.getInt8(o + 1);
    const count = view.getUint16(o + 2, true);
    cells.push({
      x,
      y,
      start: total,
      count,
      card: cardAt.get(`${x},${y}`) ?? null,
      // Mood of the card of the cell, or of the card that would go there.
      mood: deck.board[i],
    });
    total += count;
  }

  const bytes = new Uint8Array(buffer, 4 + cellCount * 4);
  const shapes = new Float32Array(total * STRIDE);
  const span = 1 + 2 * COORD_MARGIN;
  for (const cell of cells) {
    const mood = cell.mood;
    for (let i = cell.start; i < cell.start + cell.count; i++) {
      const b = i * 6;
      const packed = bytes[b] | (bytes[b + 1] << 8) | (bytes[b + 2] << 16);
      const cx = ((packed & 0xfff) / 4095) * span - COORD_MARGIN;
      const cy = ((packed >> 12) / 4095) * span - COORD_MARGIN;
      const size = (bytes[b + 3] / 255) * R_MAX;
      const angle = bytes[b + 4];
      const color = bytes[b + 5];
      const o = i * STRIDE;
      if (angle === 255) {
        shapes[o] = shapes[o + 2] = cx;
        shapes[o + 1] = shapes[o + 3] = cy;
        shapes[o + 6] = color;
        shapes[o + 8] = size;
      } else {
        const a = (angle / 255) * 2 * Math.PI;
        const hx = (Math.cos(a) * size) / 2;
        const hy = (Math.sin(a) * size) / 2;
        shapes[o] = cx + hx;
        shapes[o + 1] = cy + hy;
        shapes[o + 2] = cx - hx;
        shapes[o + 3] = cy - hy;
        shapes[o + 6] = color + 3;
        shapes[o + 8] = 0;
      }
      shapes[o + 4] = cell.x;
      shapes[o + 5] = cell.y;
      shapes[o + 7] = mood;
    }
  }

  // On a map that wraps around, going out on one side comes back on the other.
  const cellAt = (x, y) => {
    let column = x - left;
    if (wrap) column = ((column % width) + width) % width;
    const row = y - bottom;
    return column >= 0 && column < width && row >= 0 && row < height ? cells[row * width + column] : null;
  };

  return { ...deck, cells, shapes, cellAt, wind: new Int8Array(wind) };
}

/**
 * The shapes on the card of a cell: its own and the ones of the cells around
 * that overlap it. Seven floats per shape: x1, y1, x2, y2 (relative to the
 * cell), radius (0 for dashes), color index (0-2 dots, 3-5 dashes), mood of
 * the cell it comes from.
 */
export function cardShapes(deck, cell) {
  const s = deck.shapes;
  const found = [];
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const other = deck.cellAt(cell.x + dx, cell.y + dy);
      if (!other) continue;
      for (let i = other.start; i < other.start + other.count; i++) {
        const o = i * STRIDE;
        const reach = s[o + 8] || 0.005;
        const x1 = s[o] + dx;
        const y1 = s[o + 1] + dy;
        const x2 = s[o + 2] + dx;
        const y2 = s[o + 3] + dy;
        const outside =
          Math.max(x1, x2) < -reach ||
          Math.min(x1, x2) > 1 + reach ||
          Math.max(y1, y2) < -reach ||
          Math.min(y1, y2) > 1 + reach;
        if (!outside) found.push(x1, y1, x2, y2, s[o + 8], s[o + 6], other.mood);
      }
    }
  }
  return new Float32Array(found);
}

export function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

export function logoUrl(mood) {
  return `img/logo-${mood.name.toLowerCase()}.svg`;
}

export function loadImage(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}
