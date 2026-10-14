# Knowledge Platform design system

The source of truth is `src/kp/service/static/app.css`; this file explains the choices behind it. It replaces the
first generated recommendation (navy top bar, amber accent, Fira Code titles, uppercase labels, dense dashboard),
which the owner rejected on 2026-10-14 as heavy and lifeless.

## Direction: a field guide to your data

Light, fresh and calm, with colour that means something. Every kind of thing in a database has one hue and keeps it
on every page, in the graph, in charts and in small dots next to labels. Character comes from typography and from
the product's own content (a live map of the workspace's tables), not from decoration.

## Rules

- Light by default. Dark is an opt-in toggle (sun and moon icon), never the system default.
- No gradients anywhere. No decorative colour: a colour always names a kind of thing or a state.
- One moving moment per page at most (the data map growing into place, the sign-in diagram drawing once). Motion
  that answers an action is fine; no fade-up on every card. Respect reduced motion.
- No uppercase labels, no tracked-out eyebrows, no monospace for ordinary labels. Monospace only for real
  identifiers: table and column names, SQL, ids.
- Hierarchy through type size, weight and spacing first; borders second; shadows only for things that float
  (menus, dialogs, the composer).

## Colour

| Role | Light | Dark | Token |
|---|---|---|---|
| Page | `#f5f7f4` | `#121816` | `--paper` |
| Surface | `#ffffff` | `#19211e` | `--card` |
| Text | `#1c2b27` | `#e5ece8` | `--ink` |
| Secondary text | `#5c6a65` | `#9caaa4` | `--muted` |
| Lines | `#e2e8e3` | `#29342f` | `--line` |
| Actions (jade) | `#0e7c63` | `#2a9d7f` fill, `#4cc9a4` text | `--btn`, `--bar` |
| Tables | `#4a5bd4` | `#8494f2` | `--c-asset` |
| Columns | `#1a8fc4` | `#5bbfe8` | `--c-field` |
| Meanings (concepts) | `#d98a12` | `#f0b44a` | `--c-concept` |
| Metrics | `#a04fc0` | `#cf8ae3` | `--c-metric` |
| Glossary terms | `#d24c6c` | `#ee7e97` | `--c-term` |
| Sources | `#0e7c63` | `#4cc9a4` | `--c-source` |

Each kind also has a `-soft` tint for backgrounds. Use `<i class="dot asset"></i>` (asset, field, concept, metric,
term, source) beside a label to name its kind.

## Type

- Headings and big numbers: Bricolage Grotesque 600 to 650, tight tracking (`--display`). Page titles 32px.
- Interface and reading text: Instrument Sans 400 to 600, 15px base, 1.55 line height (`--sans`).
- Identifiers and SQL: JetBrains Mono (`--mono`).

## Components

- Top bar: white, brand mark (a table, a column and a meaning joined), the workspace as a pill that scopes the
  links, text links with a jade underline on the current page, a theme icon and the person's initials.
- Cards: white, 1px line, 16px radius, no shadow. Linked cards gain a soft shadow on hover.
- Buttons: 10px radius; primary is solid jade; secondary is white with a line; danger is red text.
- Badges: soft tinted pills (done green, failed red, running blue, owner jade).
- Setup steps: a track of four numbered circles joined by a line that turns jade as steps complete (vertical on
  phones). Numbers are used only because the steps are a real sequence.
- Data map (`datamap.js`): tables as circles sized by column count, blue when mapped to an entity and grey
  otherwise, joins as lines; hover lights up a table's joins; click opens the table in the Data page.
