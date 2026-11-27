# Labelling brief: which BASE procedure, if any, is this TED notice?

You are labelling Portuguese public contracts published twice: once in the EU's
Tenders Electronic Daily (TED) and once in BASE, Portugal's public-procurement
portal. The labels train and evaluate the model that links the two, so
accuracy matters more than speed, and an honest "unsure" is better than a
guess.

## Input

A dossier file with blocks like:

```
CASE cv-xxxxxxxx
TED  buyer: <name> [NIF <9 digits>]
     award notice <date>; other notices: <date> (<kind>), ...
     title: <title as published>
     awarded: EUR <value>; estimated EUR <value>; procedure <type>; tenders <n>; framework <yes/no>
     CPV <code>; place <NUTS>
     winners: <name> [VAT <id>]; ...
  [A] BASE procedure <id> — <procedure type>; <n> contracts
     signed <first date> … <last date>; on portal <date>; award decision <date>
     base price EUR <value>; contracts total EUR <value>
     - <contract title> — EUR <value> — signed <date> — <CPV> — winner: <name> [VAT]; bidders: <names>
     ...
  [B] ...
```

TED reports one **procedure** (all lots awarded in one notice, the value is
their total). BASE has one line per **contract**, usually one per lot; a BASE
procedure groups them. Candidates are BASE procedures of the same buyer signed
around the TED notice. They are listed in random order. Some blocks show no
NIF or VAT; that is deliberate.

## Decide

For each case, name the candidates that are **the same procurement** as the
TED notice: the same award, reported to both registers. Usually one, often
none; two only when BASE split one procurement into two procedures.

Evidence, strongest first:
- **Winners**: the same company (same VAT/NIF, or clearly the same name).
- **Value**: the TED total equals the BASE contracts' total, or one lot, to the
  euro. Within a few percent can be VAT, rounding or a lot TED left out.
  TED values exclude VAT; BASE contract prices normally do too.
- **Dates**: BASE contracts are signed before the TED award notice, usually
  within 1–3 months (up to a year happens).
- **Title**: the same object, often the same internal reference number
  ("CP 12/2023", "5010033938"). Titles are often reworded or shortened.
- CPV, place, procedure type, number of tenders: supporting only.

**Different**, even if similar:
- the same buyer buying the same thing in another year or another procedure
  (annual cleaning, fuel, medicines, road maintenance: buyers repeat
  procedures with the same title and winner every year — the value and the
  dates decide);
- **call-offs** under a framework agreement ("ao abrigo de acordo-quadro") when
  the TED notice is the framework agreement itself — the framework is a
  different award from each later order. A BASE record of the framework
  agreement itself can be *same*;
- a TED notice and a BASE procedure with the same winner and title but a value
  that does not add up (the lot TED reports is not in this BASE procedure).

**Unsure**: the dossier does not let you decide (two candidates equally
plausible, the TED value missing and nothing else separating them, etc.).

### Recurring cases (decide them this way, every time)
- **A subset of lots.** The TED notice reports some lots of a BASE procedure
  (its value = the sum of the lots won by its winners): *same*.
- **Several BASE procedures add up** to the TED value with the same winners:
  name each of them.
- **Value off by 23% (or 6%, 13%)**: Portuguese VAT included on one side.
  With the winner, title and dates agreeing: *same, likely*.
- **TED value missing**: decide from winner, title, dates; if two candidates
  remain, *unsure*.
- **Modification notices**: a TED notice that only modifies a contract
  matches the BASE procedure of the original contract, if listed.
- **Natural persons** appear as named individuals in BASE; same rules.

## Output

One JSON line per case, in the order of the dossier:

```json
{"case": "cv-xxxxxxxx", "same": ["A"], "certainty": "certain", "note": "same winner, value to the euro, signed 3 weeks before"}
{"case": "cv-yyyyyyyy", "same": [], "certainty": "likely", "note": "no candidate has the winner; values off by 40%+"}
{"case": "cv-zzzzzzzz", "same": null, "certainty": "unsure", "note": "A and C identical annual contracts, TED value missing"}
```

- `same`: the letters of the same-procurement candidates, `[]` for none,
  `null` when unsure.
- `certainty`: `certain` (you would bet on it), `likely` (more likely than
  not, with a reason), `unsure`.
- `note`: the deciding evidence, one short sentence.

Do not look anything up outside the dossier.
