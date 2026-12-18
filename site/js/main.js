import { drawSide } from "./card.js";
import { loadDeck } from "./data.js";
import { Wind } from "./wind.js";

const RELEASES = "https://github.com/ddorn/vent-frais/releases";
const SOURCE = "https://github.com/ddorn/vent-frais";

const TEXTS = {
  en: {
    tagline: "A deck of questions to spark discussions.",
    continents: "Continents",
    about: "The game",
    closeAbout: "Close",
    draw: "Draw a card",
    drawAnother: "Draw another",
    close: "Back to the wind",
    language: "Language",
    loading: "Loading the wind…",
    failed: "The wind could not be displayed: this browser does not support WebGL 2.",
    failedLoading: "The wind could not be loaded. Check your connection, then reload the page.",
    cover: (count) => `Cover the ${count} cards I turned over`,
    aboutBody: (count) => `
      <p>Vent Frais, “fresh wind” in French, is a deck of ${count} questions made to spark
      interesting discussions. It has no rules. The questions are raw material: draw one
      over dinner, pick a few for a long walk, build a workshop around them, or invent your
      own way to use them.</p>
      <p>The back of each card is a piece of one large map of the wind around the Earth, drawn
      with dots and dashes. Put the cards side by side and the map comes together. This page
      is that map, still in one piece: tap it and the card of that place is cut out of
      the wind. The cards you turned over stay visible.</p>
      <h3>Get the cards</h3>
      <p>The deck is free to print. <a href="${RELEASES}">Download the PDF</a> and print it on
      thick paper, 300 g/m² or more, with cards of 8 or 10 cm. Ours are 10 × 10 cm on satin
      paper.</p>
      <p>For a deck with your own questions, write to vent-frais AT therandom DOT space.</p>
      <p class="credits">By Diego Dorn and Alexandre Variengien.
      The <a href="${SOURCE}">code that draws the cards</a> is open.</p>`,
  },
  fr: {
    tagline: "Un jeu de questions pour lancer des discussions.",
    continents: "Continents",
    about: "Le jeu",
    closeAbout: "Fermer",
    draw: "Tirer une carte",
    drawAnother: "En tirer une autre",
    close: "Retour au vent",
    language: "Langue",
    loading: "Le vent se lève…",
    failed: "Le vent ne peut pas s’afficher : ce navigateur ne gère pas WebGL 2.",
    failedLoading: "Le vent n’a pas pu être chargé. Vérifie ta connexion, puis recharge la page.",
    cover: (count) =>
      count > 1 ? `Recouvrir les ${count} cartes que j’ai retournées` : "Recouvrir la carte que j’ai retournée",
    aboutBody: (count) => `
      <p>Vent Frais est un jeu de ${count} questions faites pour lancer des discussions
      intéressantes. Il n’a pas de règles. Les questions sont une matière première :
      tires-en une pendant un repas, choisis-en quelques-unes pour une longue marche,
      construis un atelier autour, ou invente ta propre façon de t’en servir.</p>
      <p>Le dos de chaque carte est un morceau d’une grande carte des vents autour de la
      Terre, dessinée en points et en traits. Mises côte à côte, les cartes reforment la
      carte entière. Cette page est cette carte, encore en un seul morceau : touche-la
      et la carte de cet endroit se découpe dans le vent. Les cartes que tu as
      retournées restent visibles.</p>
      <h3>Obtenir les cartes</h3>
      <p>Le jeu est libre à imprimer. <a href="${RELEASES}">Télécharge le PDF</a> et
      imprime-le sur du papier épais, 300 g/m² ou plus, avec des cartes de 8 ou 10 cm. Les
      nôtres font 10 × 10 cm sur du papier satiné.</p>
      <p>Pour un jeu avec tes propres questions, écris à vent-frais AT therandom DOT space.</p>
      <p class="credits">Par Diego Dorn et Alexandre Variengien.
      Le <a href="${SOURCE}">code qui dessine les cartes</a> est ouvert.</p>`,
  },
};

const $ = (selector) => document.querySelector(selector);
const canvas = $("#map");
const header = $(".top");
const dock = $(".dock");
const stage = $("#stage");
const cardElement = $("#card");
const backCanvas = $(".side.back");
const frontCanvas = $(".side.front");
const drawButton = $("#draw");
const coverButton = $("#cover");
const coastButton = $("#coasts");
const status = $("#status");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

// The deck that covers the whole Earth, see world_deck.py, or with ?map=deck
// in the address, the map of the printed deck.
const parameters = new URLSearchParams(location.search);
const directory = parameters.get("map") === "deck" ? "data/deck" : "data/world";

let deck;
let wind;
let logos;
let language = stored("language") in TEXTS ? stored("language") : browserLanguage();
let openCell = null;
let busy = false;
/** Whether the address changed during a sequence of animations, see followAddress. */
let addressChanged = false;
/** The view to go back to when the open card is closed. */
let viewBefore = null;
/** Ids of the cards that were turned over. */
let turned = new Set();

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const duration = () => (reducedMotion.matches ? 0 : 850);

function stored(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null; // Storage can be unavailable.
  }
}

function store(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // The value only lasts for this visit then.
  }
}

function browserLanguage() {
  return navigator.language?.startsWith("fr") ? "fr" : "en";
}

// ---- Texts

function applyTexts() {
  const texts = TEXTS[language];
  document.documentElement.lang = language;
  for (const element of document.querySelectorAll("[data-text]")) {
    element.textContent = texts[element.dataset.text];
  }
  for (const element of document.querySelectorAll("[data-label]")) {
    element.setAttribute("aria-label", texts[element.dataset.label]);
    if (element.matches("button")) element.title = texts[element.dataset.label];
  }
  for (const button of document.querySelectorAll("[data-language]")) {
    button.setAttribute("aria-pressed", button.dataset.language === language);
  }
  drawButton.textContent = openCell ? texts.drawAnother : texts.draw;

  if (!deck) return;
  $("#about-body").innerHTML = texts.aboutBody(playable().length);
  showTurnedCount();
  showCardTexts();
}

function showCardTexts() {
  if (!openCell) return;
  const card = openCell.card;
  $("#question").textContent = card[language].replaceAll("<big>", "");
  drawSide(frontCanvas, deck, openCell, { text: card[language] });
}

// ---- Cards

const playable = () => deck.cards.filter((c) => !c.title);
const cellOf = (card) => deck.cellAt(card.x, card.y);

function showTurnedCount() {
  coverButton.textContent = TEXTS[language].cover(turned.size);
  coverButton.hidden = turned.size === 0;
}

function rememberTurned(card) {
  turned.add(card.id);
  store("turned", JSON.stringify([...turned]));
  showTurnedCount();
}

/** Where the open card goes: between the header and the dock. */
function cardLayout() {
  const top = innerHeight < 560 ? 8 : header.getBoundingClientRect().bottom;
  const bottom = dock.getBoundingClientRect().top;
  const room = bottom - top;
  const size = Math.max(160, Math.min(innerWidth - 24, room - 16, 640));
  return { size, x: innerWidth / 2, y: top + room / 2 };
}

function placeCard(layout) {
  const dpr = Math.min(devicePixelRatio || 1, 3);
  cardElement.style.width = cardElement.style.height = `${layout.size}px`;
  cardElement.style.left = `${layout.x - layout.size / 2}px`;
  cardElement.style.top = `${layout.y - layout.size / 2}px`;
  stage.style.perspectiveOrigin = `${layout.x}px ${layout.y}px`;
  for (const side of [backCanvas, frontCanvas]) {
    side.width = side.height = Math.round(layout.size * dpr);
  }
  drawSide(backCanvas, deck, openCell, { logo: logos[openCell.card.mood] });
  showCardTexts();
}

/** Put the card element exactly over its cell of the map. */
function putCardOnMap(layout) {
  const rect = wind.cellRect(openCell);
  const dx = rect.left + rect.width / 2 - layout.x;
  const dy = rect.top + rect.height / 2 - layout.y;
  const scale = `${rect.width / layout.size}, ${rect.height / layout.size}`;
  cardElement.style.transform = `translate(${dx}px, ${dy}px) scale(${scale})`;
}

/** Stop the wind over a cell and cut its card out of it. */
async function reveal(cell) {
  wind.holdStill(cell);
  if (wind.revealed(cell) < 1) rememberTurned(cell.card);
  // Also the time for the shapes to come to rest.
  await wind.setRevealed([cell], true);
}

/** Cut the card of a cell out of the wind, lift it and turn it over. */
async function openCard(cell) {
  wind.interactive = false;
  if (!wind.atRest(cell)) await reveal(cell);

  openCell = cell;
  dock.dataset.state = "card";
  drawButton.textContent = TEXTS[language].drawAnother;
  const layout = cardLayout();
  cardElement.classList.add("instant");
  cardElement.classList.remove("lifted", "flipped");
  stage.hidden = false;
  placeCard(layout);
  putCardOnMap(layout);
  wind.hidden = cell;
  wind.setDim(0.3);

  cardElement.getBoundingClientRect(); // The card starts from the map.
  cardElement.classList.remove("instant");
  cardElement.classList.add("lifted", "flipped");
  cardElement.style.transform = "";
  await wait(duration());
}

async function closeCard() {
  cardElement.classList.remove("lifted", "flipped");
  putCardOnMap(cardLayout());
  wind.setDim(1);
  await wait(duration());

  stage.hidden = true;
  wind.hidden = null;
  wind.holdStill(null);
  openCell = null;
  wind.interactive = true;
  dock.dataset.state = "map";
  drawButton.textContent = TEXTS[language].draw;
}

/** Run a sequence of animations, ignoring the actions that arrive meanwhile. */
async function sequence(steps) {
  if (busy) return;
  busy = true;
  try {
    await steps();
  } finally {
    busy = false;
  }
  if (addressChanged) followAddress();
}

// Each card has its address, with its id after the #, and the wind has the
// address without one. Opening and closing a card adds to the history of the
// browser, so that its back button goes back to what was shown before.

const cardInAddress = () => deck.cards.find((c) => `#${c.id}` === location.hash) ?? null;

/** Put the open card, or the wind, in the address. */
function showInAddress() {
  const hash = openCell ? `#${openCell.card.id}` : "";
  if (location.hash !== hash) history.pushState(null, "", location.pathname + location.search + hash);
}

/** Show what the address says, after the back or forward button of the browser. */
function followAddress() {
  addressChanged = busy;
  if (busy) return;
  const card = cardInAddress();
  if (card === (openCell?.card ?? null)) return;
  sequence(async () => {
    if (openCell) await closeCard();
    if (card) await diveTo(cellOf(card));
    else viewBefore = null;
  });
}

/** A card that was not turned over yet, as long as there is one. */
function nextCard() {
  let candidates = playable().filter((c) => !turned.has(c.id));
  if (!candidates.length) candidates = playable().filter((c) => c !== openCell?.card);
  return cellOf(candidates[Math.floor(Math.random() * candidates.length)]);
}

/** Dive to a cell, to where its card will open, then open it. */
async function diveTo(cell) {
  dock.dataset.state = "card";
  const layout = cardLayout();
  wind.interactive = false;
  viewBefore ??= wind.view();
  const flight = wind.flyToCell(cell, {
    screenX: layout.x,
    screenY: layout.y,
    size: layout.size,
  });
  // The card starts to appear on the way.
  await Promise.all([flight, wait(duration() * 0.5).then(() => reveal(cell))]);
  await openCard(cell);
}

/** Open the card of a cell. From far, the view dives to it first. */
const pick = (cell) =>
  sequence(async () => {
    await (wind.far() ? diveTo(cell) : openCard(cell));
    showInAddress();
  });

const draw = () =>
  sequence(async () => {
    const cell = nextCard();
    if (openCell) await closeCard();
    await diveTo(cell);
    showInAddress();
    drawButton.focus({ preventScroll: true });
  });

const close = () =>
  sequence(async () => {
    if (!openCell) return;
    const back = viewBefore;
    viewBefore = null;
    await closeCard();
    showInAddress();
    drawButton.focus({ preventScroll: true });
    if (back) await wind.flyTo(back);
  });

const cover = () =>
  sequence(async () => {
    $("#about").close();
    const cells = deck.cards.filter((c) => turned.has(c.id)).map(cellOf);
    turned = new Set();
    store("turned", "[]");
    applyTexts();
    await wind.setRevealed(cells, false);
  });

// ---- Events

function listen() {
  wind.onTap = (cell) => {
    if (cell.card) pick(cell);
  };
  addEventListener("popstate", followAddress);
  drawButton.addEventListener("click", draw);
  coastButton.addEventListener("click", () => showCoasts(coastButton.getAttribute("aria-pressed") !== "true"));
  $("#close").addEventListener("click", close);
  coverButton.addEventListener("click", cover);

  // On the open card: swipe to draw another, tap to turn it over,
  // tap around it to go back to the wind.
  let down = null;
  stage.addEventListener("pointerdown", (e) => {
    down = { x: e.clientX, y: e.clientY };
  });
  stage.addEventListener("pointerup", (e) => {
    if (!down || busy) return;
    const dx = e.clientX - down.x;
    const dy = e.clientY - down.y;
    down = null;
    if (Math.abs(dx) > 60 && Math.abs(dx) > Math.abs(dy)) draw();
    else if (Math.hypot(dx, dy) > 10) return;
    else if (e.target.closest("#card")) cardElement.classList.toggle("flipped");
    else close();
  });

  addEventListener("keydown", (e) => {
    if ($("#about").open || !openCell) return;
    if (e.key === "Escape") close();
    if (e.key === "ArrowRight") draw();
  });

  addEventListener("resize", () => {
    if (!openCell || busy) return;
    cardElement.classList.add("instant");
    placeCard(cardLayout());
    cardElement.getBoundingClientRect();
    cardElement.classList.remove("instant");
  });
}

for (const button of document.querySelectorAll("[data-language]")) {
  button.addEventListener("click", () => {
    language = button.dataset.language;
    store("language", language);
    applyTexts();
  });
}
$("#about-open").addEventListener("click", () => $("#about").showModal());
$("#about").addEventListener("click", (e) => {
  if (e.target === e.currentTarget) e.currentTarget.close();
});

/**
 * With ?lab in the address, a panel to tune the movement of the wind.
 * The settings can also be given in the address, for example ?travel=0.5.
 */
function setupLab() {
  const params = parameters;
  const settings = wind.settings;
  const ranges = { travel: [0, 0.8], period: [4, 40], back: [0.1, 0.6] };

  for (const name of Object.keys(ranges)) {
    if (params.has(name)) settings[name] = Number(params.get(name));
  }
  if (!params.has("lab")) return;

  const lab = document.createElement("form");
  lab.className = "lab";
  for (const [name, [min, max]] of Object.entries(ranges)) {
    const input = document.createElement("input");
    Object.assign(input, { type: "range", min, max, step: (max - min) / 100, value: settings[name] });
    input.addEventListener("input", () => (settings[name] = Number(input.value)));
    const label = document.createElement("label");
    label.append(name, input);
    lab.append(label);
  }
  document.body.append(lab);
}

// ---- Land

let land = null;
const loadLand = () => (land ??= fetch(`${directory}/land.json`).then((r) => (r.ok ? r.json() : Promise.reject(r.status))));

/**
 * With ?land in the address, the land of the Earth is a little lighter under
 * the wind. A color can be given to try it, as in ?land=10315c.
 */
async function setupLand() {
  if (!parameters.has("land")) return;
  const color = /^[0-9a-f]{6}$/i.test(parameters.get("land")) ? `#${parameters.get("land")}` : undefined;
  wind.showLand((await loadLand()).land, color);
}

const coastCanvas = document.createElement("canvas");
coastCanvas.className = "coast";
let coastFrame = null;

/** Draw the coasts of the Earth over the wind, or stop drawing them. */
async function showCoasts(shown) {
  coastButton.setAttribute("aria-pressed", shown);
  store("coasts", shown ? "1" : "");
  cancelAnimationFrame(coastFrame);
  coastCanvas.remove();
  if (!shown) return;

  let lines;
  try {
    lines = (await loadLand()).coast;
  } catch (error) {
    console.error(error);
    land = null;
    coastButton.setAttribute("aria-pressed", false);
    return;
  }
  if (coastButton.getAttribute("aria-pressed") !== "true") return;
  canvas.after(coastCanvas);
  const ctx = coastCanvas.getContext("2d");

  const frame = () => {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const { width, height } = wind;
    if (coastCanvas.width !== Math.round(width * dpr) || coastCanvas.height !== Math.round(height * dpr)) {
      coastCanvas.width = Math.round(width * dpr);
      coastCanvas.height = Math.round(height * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.lineWidth = 1.25;
    ctx.lineJoin = "round";
    ctx.strokeStyle = `rgb(255 255 255 / ${0.75 * wind.dim})`;
    ctx.beginPath();
    for (const shift of wind.shifts()) {
      for (const line of lines) {
        for (let i = 0; i < line.length; i += 2) {
          const [x, y] = wind.toScreen(line[i], line[i + 1], shift);
          if (i) ctx.lineTo(x, y);
          else ctx.moveTo(x, y);
        }
      }
    }
    ctx.stroke();
    coastFrame = requestAnimationFrame(frame);
  };
  cancelAnimationFrame(coastFrame);
  coastFrame = requestAnimationFrame(frame);
}

// ---- Start

async function start() {
  applyTexts();
  status.textContent = TEXTS[language].loading;
  try {
    deck = await loadDeck(directory);
  } catch (error) {
    console.error(error);
    status.textContent = TEXTS[language].failedLoading;
    return;
  }
  try {
    wind = new Wind(canvas, deck);
  } catch (error) {
    console.error(error);
    status.textContent = TEXTS[language].failed;
    applyTexts();
    return;
  }
  try {
    [logos] = await Promise.all([wind.logos, document.fonts.load('30px "Arbutus Slab"')]);
  } catch (error) {
    console.error(error);
    status.textContent = TEXTS[language].failedLoading;
    return;
  }
  // A phone can take the graphics away from a page left in the background:
  // when it gives them back, the page starts again where it was.
  canvas.addEventListener("webglcontextlost", (event) => event.preventDefault());
  canvas.addEventListener("webglcontextrestored", () => location.reload());

  try {
    const ids = new Set(JSON.parse(stored("turned") ?? "[]"));
    turned = new Set(deck.cards.filter((c) => ids.has(c.id)).map((c) => c.id));
  } catch {
    turned = new Set();
  }
  wind.setRevealed(deck.cards.filter((c) => turned.has(c.id)).map(cellOf), true, { duration: 0 });

  status.textContent = "";
  applyTexts();
  setupLab();
  setupLand();
  if (stored("coasts")) showCoasts(true);
  listen();
  drawButton.disabled = false;
  document.body.classList.add("ready");
  wind.intro();

  const linked = cardInAddress();
  if (linked) await sequence(() => diveTo(cellOf(linked)));
}

start();
