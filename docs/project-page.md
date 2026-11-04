# Project page

The static GitHub Pages source is in `app/`. This revision keeps the original
centered header, resource links, narrow article layout, and cream/green palette.
It replaces Sora and Manrope with self-hosted Source Sans 3 headings and Lato
body text, removes the small uppercase section labels, and uses descriptive
headings and captions. Font licenses are in `app/assets/fonts/paper/`.

Preview with:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory app
```

The header says "Accepted to WACV 2027". Retain the arXiv citation until
proceedings metadata is available. The existing GitHub Pages workflow deploys
`app/` on a push to `main`; local edits do not publish.

## Results and icons

The cross-method table is transcribed from `figs/polygon_metrics.tex` in
<https://arxiv.org/src/2607.04449v2>. It includes all seven method/backbone rows
and all reported metrics. The main table omits extended methodological notes;
consult the paper for count aggregation, matched-boundary, and cross-sensor
metric qualifications and differences in training exposure.
Overall metrics and PQ by field area are split into separate tables. The field-size
section highlights small- and medium-field results, with all seven rows and
three size bins retained. Tables scroll horizontally on smaller screens.

Paper/code icons are inline SVG. The Hugging Face logo is served locally from
`app/assets/huggingface.svg`, obtained from Hugging Face's official
`/front/assets/huggingface_logo-noborder.svg` asset.

Dataset details use a two-column table with shaded row labels and horizontal
dividers. Text wraps within cells on narrow screens.

Author superscripts follow the arXiv v2 affiliations: Taylor Geospatial (1),
Microsoft AI for Good Research Lab (2), and Arizona State University (3).
Author names link to personal sites, with LinkedIn used for Jennifer Marcus.
The acceptance line is separate from affiliations; the hero sits 18 px below
the resource navigation.
