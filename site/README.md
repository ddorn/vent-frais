# The website of Vent Frais

A map of the wind around the whole Earth, in one piece, drawn like the backs of the cards side by side, without their logos, and gently moving. Tapping it cuts the card of that place out of the wind and flips it to show its question. Each card has its own address, and a button draws the coasts of the continents over the wind.

It is a static site, deployed to GitHub Pages by [a workflow](../.github/workflows/pages.yml) on each push to `master`. To see it locally, from the root of the repository:
```bash
python -m http.server --directory site
```

## Data

The map of the site is not the one of the printed deck, which only covers a part of the Earth: it is a deck of square cards of equal area that cover the whole Earth, with the north up, and with dots and dashes generated the same way. It is made from the CSV of the questions, then exported to the data of the site, from the root of the repository:
```bash
./world_deck.py data/questions.csv decks/world.deck
./export_web.py decks/world.deck data/questions.csv
```
The first command needs scipy. The export writes, in `data/world/`:
- `deck.json`: the questions in French and English, their mood and their position on the map,
- `shapes.bin`: the shapes of each card,
- `wind.bin`: the wind over the map,
- `land.json`: the land of the Earth, from the public domain data of [Natural Earth](https://www.naturalearthdata.com/) in `data/ne_50m_land.geojson` of the repository.
- `land.png`: the same land as a small picture, for the wind to fade over it and to rise over the sea first without waiting for `land.json`.

The formats are described at the top of [export_web.py](../export_web.py).

## Adding questions

Add them to the CSV, with an ID, the question in both languages and a mood, and run both commands again. The map is 18 × 6 cards up to 108 questions, and gets one column or one row bigger when it is full. Every card gets a new place, and a map of another size has other dots and dashes.

## The printed deck

A printed deck can be exported too, to `data/deck/`, and seen with `?map=deck` in the address:
```bash
./export_web.py vent-frais-24-03-24.deck data/questions.csv
```

## Options in the address

- `?land` makes the land a little lighter under the wind, `?land=10315c` in another color.
- `?dimland=0.5` fades the wind over land, here by half, and `?dimsea=0.5` over the sea.
- `?intro=` chooses how the wind rises when the page opens: `sea` over the sea first then over the land, which is the default, `rise` from the middle of the screen, `land` over the land first, or `coasts`, where the coasts are drawn first and fade as the wind rises.
- `?lab` shows a panel to tune the movement of the wind, the land and the intro, and to replay the intro. The address follows the panel, to share what it shows.

The button above the globe pauses the wind: its dots and dashes settle at their place on paper.

## Files

- `index.html`, `style.css`: the page.
- `js/main.js`: the texts, and what happens when a card is opened or closed.
- `js/wind.js`: the map, drawn with WebGL.
- `js/card.js`: the two sides of a card, with the text laid out like in print.
- `js/data.js`: loading the data.
