# AspectRec Beamer template (HUST red)

This folder keeps the HUST red Beamer theme, the official red PowerPoint
references, and the AspectRec progress deck.

## Files

- `checkpoint_presentation.tex`: 16:9 English deck with exactly five slides:
  title and goal, problem and RQs, approach, current results, next steps.
- `beamerthemeHUST.sty` and the four HUST theme `.sty` files: theme implementation.
- `hust-core.sty`: theme options, brand colors, and layout helpers.
- `assets/`: red HUST backgrounds and shared HUST logo assets.
- `references/[HUST] - RED PPT TEMPLATE 2026 - 16x9.pptx`
- `references/[HUST] - RED PPT TEMPLATE 2026 - 4x3.pptx`

Blue theme assets, blue PowerPoint references, sample decks, compiled previews,
and optional academic setup files have been removed from this project copy.

## Build

Compile from this directory with LuaLaTeX:

```bash
latexmk -lualatex checkpoint_presentation.tex
```

The deck is configured for the red theme and 16:9 ratio. The common theme
implementation remains modular; use the options in `checkpoint_presentation.tex`
as the maintained project configuration.

## Editing the deck

- Keep `sectionpage=none`: with `panel`, every `\section` adds an extra slide.
- Every result on a slide must come from a file in `../results/`. Sources are
  not printed on the slides; keep them in the `% Source (not shown on the
  slide): ...` comment at the end of each frame. Do not type new numbers by hand.
- Content frames use `[c]` so the blocks sit centred below the header.
- Mark analyses made after seeing a test set as supplementary.
