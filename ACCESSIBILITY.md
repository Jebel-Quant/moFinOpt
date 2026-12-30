# Accessibility

We want everyone to be able to use moFinOpt and its documentation, including people who use a
screen reader, a keyboard instead of a mouse, magnification or their own colours. This page says
what works, what doesn't yet and how to tell us about a problem.

Our target for the [documentation site](https://jebel-quant.github.io/moFinOpt/) is
[WCAG 2.2](https://www.w3.org/TR/WCAG22/), level AA. We don't claim to meet it yet.

## Reporting a problem

Open a
[documentation or accessibility issue](https://github.com/Jebel-Quant/moFinOpt/issues/new?template=documentation.yml).
Tell us the page, what you tried to do, what happened, and the browser and assistive technology you
use. You don't need to know which guideline applies. If GitHub itself is the obstacle, write to the
address in [SECURITY.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/SECURITY.md).

If you need something from the documentation in another form, ask in the same way.

## The library

moFinOpt is a Python library without a graphical interface. Results are plain Python objects, and
errors and log messages are plain text: no information is given by colour or by a picture alone.

## What we checked

On 30 December 2026 we ran the automated checker [axe-core](https://github.com/dequelabs/axe-core)
4.10.3, with its WCAG A and AA rules, on seven pages of the site in light and dark mode: home, user
guide, examples, MOSEK guide, comparison, API reference and logging. Six had no violations. The API
reference had one kind, labels that were too faint in light mode, which has since been fixed.

The lines, bars and markers in the notebooks' charts have a contrast of at least 3:1, and a test
keeps it so. Their ten colours come in an order in which neighbours stay distinct for colour-blind
readers, as far as a simulation can tell.

An automated check finds only some of the problems. We have not yet tested with a screen reader or
with the keyboard alone, and have not run the checker on the other pages or the notebooks.

## Known problems

| Where | Problem | What you can use instead |
|---|---|---|
| Notebooks | Charts have no text description. In charts with several lines or areas, often only the colour and the legend say which is which; pointing at one with the mouse shows its name. | The [notebook sources](https://github.com/Jebel-Quant/moFinOpt/tree/main/docs/notebooks) are plain Python and compute the numbers behind each chart |
| Both PDF books | The files are not tagged, so a screen reader may lose headings, tables, formulas and reading order. | The [LaTeX sources and example scripts](https://github.com/Jebel-Quant/moFinOpt/tree/main/docs), in the `introduction` and `companion` folders |

## For contributors

- **Headings:** use them in order, without skipping a level.
- **Links:** the text says where the link goes; avoid "here".
- **Images and charts:** give every image alternative text, and state a chart's main point in the
  text next to it.
- **Colour:** never use it as the only signal. Add a label, a sign, a marker shape or a dash
  pattern. Text needs a contrast of at least 4.5:1, and lines and markers 3:1.
  In a notebook, use its `PALETTE` rather than new colours.
- **Code and output:** paste them as text, not as a screenshot.
- **Tables:** give them a header row, and use them for data, not for layout.

The site's theme and base configuration come from [rhiza](https://github.com/Jebel-Quant/rhiza),
so fixes to those belong there.
