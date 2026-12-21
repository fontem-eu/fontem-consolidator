<!-- The brief the company-match v4 hand labels were made with (ml/build_label_set.py dossiers,
     ml/merge_labels.py). Round 1 used it without "Recurring cases"; the 146 round-1 pairs those
     cases cover were relabelled under this version, round 2 was labelled under it. Round 3
     (2026-12-21, drawn by model score) added the company / partnership case. -->

# Labelling brief: are these two records the same legal entity?

You are labelling pairs of company records from European public-procurement and
company-register data. The labels train and evaluate an entity-matching model, so
accuracy matters more than speed, and an honest "unsure" is better than a guess.

## Input
A dossier file with blocks like:

```
PAIR lbl-xxxxxxxxxx
A: <name> / <other spellings of the same cluster>  [cluster of N]
   register: legal form <ISO 20275 code>; seat <city, postal>; seat region <NUTS>; vat ...; lei ...
   contracts: <n> (<first year>-<last year>)
   value: EUR <min> - <max>
   buyers: <public buyer> xN; ...
   sectors: <CPV division> xN, ...
   places: <NUTS codes where the work is done>
   - <contract title>              (up to 5, most recent first, original language)
   won contracts together with: <other companies awarded the same contracts>
B: ...
```
"A" and "B" can each be a cluster of records already known to be one company
(all its spellings are listed). Some blocks show no identifiers; that is deliberate.

## Decide
**same** — A and B are one legal entity (one registered company, association,
foundation, public enterprise or sole trader), whatever the spelling: abbreviations,
legal-form written out or dropped ("Sp. z o.o." / "Spółka z ograniczoną
odpowiedzialnością"), punctuation, accents, typos, word order, a former name, a
translated name, an address or lot number glued to the name, a branch or
establishment of the same legal person ("Oddział", "Sucursal en España",
"Zweigniederlassung", "Rappresentanza Generale", "Irish branch").

**different** — two legal entities, even if closely related: parent and
subsidiary, holding and operating company ("SGPS" / "S.A."), sister companies of
one group in different countries or regions ("X Polska Sp. z o.o." / "X GmbH",
"Stadtwerke A" / "Stadtwerke B"), a club and its company, a public body and the
company it owns, a joint venture or consortium and its members, franchisees,
two people or firms who happen to share a common name (two "Martins & Filhos,
Lda" in different towns; two "Junta de Freguesia de Santa Maria").

**unsure** — the dossier does not let you decide (e.g. a generic name, no
contracts or register facts on one side, nothing that ties or separates them).

### Recurring cases (decide them this way, every time)
- **Joint bids.** A record that names a grouping — several firms in one name,
  a consortium word (konsorcjum, ARGE, groupement, RTI/ATI, UTE, THV, sdružení,
  Bietergemeinschaft, "joint venture") — is *different* from each of its
  members, including the leader. Two records naming the same grouping with the
  same members are *same*. A record naming one firm with only its role
  ("X – lider konsorcjum", "X, vedoucí společník sdružení") and no other member
  is that firm: *same* as X.
- **Branches, units, locations.** "X Oy Oulu" / "X Oy Länsi-Suomi", "X GmbH
  Niederlassung Wien", "X organizační složka": units of one legal person are *same*.
- **Legal form changed.** The same distinctive name, trade and buyers under two
  legal forms (S.p.A. / S.r.l., Lda / S.A.) is usually one legal person converted:
  *same, likely*. With different seats, trades or overlapping years as separate
  firms: *different*.
- **A company and the partnership of its name.** "X GmbH" and "X GmbH & Co. KG",
  "X Sp. z o.o." and "X Sp. z o.o. Sp. k." / "S.K.A." are two firms as often as one
  that converted (25 of 35 groups checked against the registers, 2026-12-21).
  Different numbers shown: *different*. Otherwise *unsure*, however alike the rest.
- **Placeholders.** Text that names no firm ("SA", "Opdracht is niet gegund",
  "Los 21 Rahmenvereinbarungspartner 3", notice boilerplate) is *different*
  from any real firm; two placeholders are *unsure*.
- Use only the dossier. Your own knowledge of particular companies (renames,
  mergers, groups) is not evidence here, however sure you are of it.

## Evidence, roughly in order of weight
1. Identifiers when shown: two different valid VAT / register numbers / LEIs mean two
   entities (unless one is an obvious one-digit typo of the other — then say so).
2. Register facts: legal form codes, seat city / postal code, seat region.
3. What they do: contract titles and sectors (same trade?), buyers (same public
   buyers or region?), places, price levels, years active.
4. Names: distinctive vs generic. "Euroimmun Polska" twice is strong; "Clean Services
   Ltd" twice is weak without context. Different numbers in names ("Lot 3" aside)
   usually mean different entities (school no. 2 / no. 5).
5. Partners: companies that won the same contract together are usually different
   firms (a consortium), unless the "partner" is a spelling of the same firm.

## Confidence
- **certain** — you would bet heavily: decisive identifier/register facts, or a
  distinctive name plus matching trade, buyers and place; or clearly different trades,
  places, legal forms or numbers.
- **likely** — the weight of evidence points one way but you can imagine being wrong.
Use "unsure" (no confidence needed) when you cannot tell.

## Output
Write one JSON object per pair, one per line, to the output file you are given:
`{"id": "lbl-...", "label": "same|different|unsure", "confidence": "certain|likely|null", "reason": "<= 15 words"}`
(`"confidence": null` for unsure.)
Label every pair in the file, in any order. Use only the dossier — no web lookups.
When finished, reply with: the count of pairs labelled and the counts per label.
