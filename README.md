# Vent Frais

You can download a copy of the cards on [the release page](https://github.com/ddorn/vent-frais/releases).
If you want to print it, I recommend using thick paper (≥300 g/m²) and a professional quality printer. Cards are best with a side of 10cm or 8cm.

Our own cards are 10×10cm on paper "Satiné 300".

If you want a custom deck, with some added question, you can reach out to vent-frais AT therandom DOT space, I'll happily make a custom version for you.

![A sample card back](./sample.png)

## Installation
All dependencies can be installed via poetry:
```bash
poetry install
```

## Usage
```bash
poetry shell
./cards.py
```

```
$ ./cards.py
Usage: cards.py [OPTIONS] COMMAND [ARGS]...

  Utility to manage decks of Vent Frais.

Options:
  --help  Show this message and exit.

Commands:
  add      Create a new card and add it to the deck.
  convert  Convert GFS forcasts into numpy arrays with wind velocities.
  edit     Edit a deck.
  gen
  new      Create a new deck.
  pdf      Generate a PDF of the deck.
  plot     Display various data.
  shapes   Convert a wind .npy file into a shapefile.
  show     Show a deck.
```

To see an example of usage, see [script.sh](./script.sh).

## Website

The website in [site/](./site) shows a map of the wind around the whole Earth, in one piece, drawn like the backs of the cards side by side, without their logos, and gently moving. Tapping it cuts the card of that place out of the wind and flips it to show its question. Each card has its own address, and a button draws the coasts of the continents over the wind.
It is a static site, deployed to GitHub Pages by [a workflow](./.github/workflows/pages.yml) on each push to `master`.

The map of the site is not the one of the printed deck, which only covers a part of the Earth: it is a deck of square cards of equal area that cover the whole Earth, with the north up, and with dots and dashes generated the same way. It is made from the CSV of the questions, then exported to the data of the site:
```bash
./world_deck.py data/questions.csv decks/world.deck
./export_web.py decks/world.deck data/questions.csv
```
The first command needs scipy. The export writes, in `site/data/world/`, `deck.json`, with the questions in French and English, their mood and their position on the map, `shapes.bin`, with the shapes of each card, `wind.bin`, with the wind over the map, and `land.json`, with the land of the Earth, taken from the public domain data of [Natural Earth](https://www.naturalearthdata.com/) in `data/ne_50m_land.geojson`.

To add questions to the site, add them to the CSV, with an ID, the question in both languages and a mood, and run both commands again. The map is 18 × 6 cards up to 108 questions, and gets one column or one row bigger when it is full. Every card gets a new place, and a map of another size has other dots and dashes.

A printed deck can be exported too, to `site/data/deck/`, and seen with `?map=deck` in the address:
```bash
./export_web.py vent-frais-24-03-24.deck data/questions.csv
```

Other things can be added to the address:
- `land` makes the land a little lighter under the wind.
- `lab` shows a panel to tune the movement of the wind.

To see the site locally:
```bash
python -m http.server --directory site
```

## Types of files

- `grib2` files are the raw data files from the GFS model, which can then be converted to windfiles using `cards.py convert`.
    Forcasts can be found at
    https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl.
    One needs to select:
     - the file ending in f000,
     - The desired level (eg. 10 m above ground)
     - The variables UGRD and VGRD
- `windfile`s are numpy arrays of shape `(lat, lon, 2)` which contain the wind velocity at each point of the grid.
    They can be converted to shapefiles using `cards.py shapes`.
- `shapefile`s are json files which contain a single list of shapes. Shapes are
    dictionaries with a key "t" associated with the type of the shape (`c` for circle,
    `l` for line) and more parameters depending on the type (c: `cx`, `cy`, `r`; l: `x1`, `y1`, `x2`, `y2`).
- `deck`s are json files which contain a list of cards and a shapefile.


![An overview of the cards, with cards seamlessly blending into each other and showing the wind patterns accros the globe](./collage.png)
