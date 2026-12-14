# AspectRec Beamer template (HUST red)

This folder keeps the HUST red Beamer theme, the official red PowerPoint
references, and a starter deck for the AspectRec project. The starter deck is
an outline; replace the red `[CẦN BỔ SUNG: ...]` prompts with verified content.

## Files

- `AspectRec_presentation.tex`: 16:9 Vietnamese deck with a cover, contents,
  six project sections, contribution slide, references slide, and closing slide.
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
latexmk -lualatex AspectRec_presentation.tex
```

The deck is configured for the red theme and 16:9 ratio. The common theme
implementation remains modular; use the options in `AspectRec_presentation.tex`
as the maintained project configuration.

## Editing the outline

The six numbered sections follow the report structure in `../bao_cao/`:

1. Bài toán
2. Motivation
3. Baseline
4. Phương pháp đề xuất
5. Đánh giá
6. Demo

Update the contribution slide from the current task tracker. Add complete
bibliographic entries to the final references slide after the citation style
has been agreed by the group.
