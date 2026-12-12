# Labelling brief (France): which DECP procedures are this TED notice?

You are labelling French public contracts published twice: in the EU's
Tenders Electronic Daily (TED) and in DECP, France's essential procurement
data. The labels train and evaluate the model that links the two, so
accuracy matters more than speed, and an honest "unsure" is better than a
guess.

## Input

A dossier file with blocks like:

```
CASE cv-xxxxxxxx
TED  buyer: <name> [SIREN ...]
     award notice <date>; other notices: <date> (<kind>), ...
     title: <title as published>
     awarded: EUR <value>; estimated ...; procedure <type>; tenders <n>; framework <yes/no>
     CPV <code>; place <NUTS>
     winners: <name> [VAT <id>]; ...
  [A] DECP procedure <id> — <procedure>; <kind>; <n> contracts
     signed <first date> … <last date>; on portal <date>; ...
     base price ?; contracts total EUR <value>
     - <contract title> — EUR <value> — signed <date> — CPV <code> — winner: <name> [VAT]
  [B] ...
```

TED reports one **procedure**: all lots awarded in one notice, with all the
winners, and their total. DECP has one line per **contract** (a lot, or one
holder of a lot). It names no procedure: the lines above were grouped by
title and date, so **the lots of one TED procedure may be spread over several
candidates**. Candidates are listed in random order.

## Decide

For each case, name **every** candidate that is part of the same procurement
as the TED notice: the same award, reported to both. Often one, sometimes
several (its lots), often none.

Evidence, strongest first:
- **Title**: the same platforms publish both, so the right candidate very
  often has the TED title word for word, alone or followed by its lot
  ("<TED title> - Lot 3 : plomberie"). Some buyers shorten or name only the
  lot ("LOT 7 TOITURE TERRASSE").
- **Winners**: the candidate's winner is among the TED winners (same number,
  or clearly the same company name; DECP uses the official name, TED what
  the buyer typed).
- **Dates**: DECP gives the notification to the winner; the TED award notice
  follows, usually within 3 months, up to a year.
- **Value**: the candidate's value is one lot, or the TED total. For a
  framework agreement either side may give the ceiling, an estimate, 0, 1 or
  nothing: a value that differs there does not speak against a match.
- CPV, place, number of tenders: supporting only.

**Different**, even if similar:
- the same purchase in another year or a relaunch ("relance") of a lot that
  was not awarded the first time: the dates and the winner decide;
- an order under a framework ("marché subséquent", "MS n° 4") when the TED
  notice is the framework itself, and the framework when the TED notice is
  the order;
- another operation of the same buyer with a similar title (another school,
  another street, another brand of equipment);
- another lot of the same operation awarded in another notice: same title
  root, but its winner is not among the TED winners and its date is months
  away.

**Unsure**: the dossier does not let you decide.

### Recurring cases (decide them this way, every time)
- **Same title root, winner not among the TED winners, dates within a few
  weeks**: a lot the TED notice leaves out or a winner named otherwise.
  *same, likely* when other lots of that candidate fit; *unsure* when nothing
  else fits.
- **Same title and dates, no winner on the DECP side**: *same* when the title
  is specific, *likely* when it is generic ("Travaux de voirie").
- **Two candidates with the same title a year apart**: only the one whose
  dates and winner fit.
- **TED modification notices**: match the DECP record of the original contract.
- **The TED notice is for one lot** (its title ends in "- Lot 8 ..."): only the
  candidate with that lot. The consultation's other lots are other awards,
  even to the same winner on the same day.
- **A candidate that holds the TED lot(s) and others besides**: *same*.
- **The same lot recorded twice in DECP** (same winner and date, another
  wording, the value missing or different): name every record of it.
- **A value 20% apart** (10%, 5.5%): one side includes VAT. With the title or
  the winner agreeing: *same*.
- **The value to the euro and the date agree, the winner's name does not**
  (a successor, a trading name, a group member): *same, likely*.
- **Small contracts with the winners of a TED framework**, weeks or months
  after it, under another title: orders, *different*.

## Output

One JSON line per case, in the order of the dossier:

```json
{"case": "cv-xxxxxxxx", "same": ["A", "D"], "certainty": "certain", "note": "both lots under the TED title, winners listed, notified 5 weeks before"}
{"case": "cv-yyyyyyyy", "same": [], "certainty": "likely", "note": "same kind of works, other street, no winner in common"}
{"case": "cv-zzzzzzzz", "same": null, "certainty": "unsure", "note": "A and C same title a month apart, no winners given"}
```

- `same`: the letters of every candidate that is part of the procurement,
  `[]` for none, `null` when unsure.
- `certainty`: `certain` (you would bet on it, for **all** the letters, named
  and not named), `likely`, `unsure`.
- `note`: the deciding evidence, one short sentence.

Do not look anything up outside the dossier.
