# Prompt log — App chart layout and holdings profile

## What I wanted

Fix visual issues in the app and improve the fact-sheet holdings section so it
felt like one coherent analytical view rather than disconnected tables and
charts.

## Prompt(s)

"Inspect the Streamlit visuals for clipped numbers, overlapping chart titles
and subtitles, undefined chart labels, and inconsistent holdings displays.
Replace weak holdings visuals with a more useful view that remains informative
for both concentrated and equal-weight funds."

## What the assistant produced

The assistant adjusted chart layout, margins, legends and title spacing to
avoid overlaps. It also revised the fact sheet so the holdings section includes
current concentration metrics, largest holdings, smallest holdings, sector
allocation and a concentration-style view that remains useful when an
equal-weight fund would make a bar chart look flat.

## What was wrong or risky

Some Streamlit and Plotly charts displayed `undefined` subtitles or placed
titles too close to legends. In the holdings section, a bar chart of largest
weights was useful for concentrated funds but less useful for equal-weight
funds because every bar looked identical. That could make the app appear less
polished even when the underlying data were correct.

## What I changed and why

I accepted the layout fixes and the broader holdings-profile design because
they improved both presentation and interpretation. The final design shows
concentration, sector exposure and smallest holdings, so a user can inspect
both where the portfolio is exposed and where the optimiser has assigned very
small weights.

