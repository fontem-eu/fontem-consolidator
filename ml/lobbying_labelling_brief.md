# Labelling brief: which company in the graph is this EU lobbying registrant?

The EU Transparency Register lists the organisations that lobby the EU institutions:
companies, trade associations, NGOs, universities, consultancies. Each registrant becomes
a record of its own in the graph, and a model links that record to the company the graph
already holds (SAME_AS). Your labels train and evaluate that model. **A wrong link is far
worse than a missed one** (it credits one organisation's contracts, ownership and money to
another, on a platform people use to check claims): an honest "unsure" beats a guess.

## Input

A dossier file with blocks like:

```
CASE lb-<register id>
REGISTRANT "<name as registered>"   in Latin letters: "..."   acronym: "..."
  category: Companies & groups; legal form as typed: GmbH; registered 2015-03-02
  head office: Düsseldorf 40549 (DEU); website: https://www.vodafone.de
  Wikidata: Q123 (by its register id | by its name)
  [A] <name> — DEU; LEI ...; register HRB 38062; VAT ...; created 2002-01-01; inactive
      also named: <alias>; <alias>
      seat <town> <postcode>; head office <town> <postcode> (<country>); in tender notices: <towns>
      websites (tender notices): <site>
      Wikidata: Q123 (the registrant's item | not the registrant's item)
      <n> contracts won; <m> filings; parent of <k>; subsidiary of <j>; <t> SAME_AS twins
  [B] ...
```

Candidates are in random order. Their facts come from registers (GLEIF's LEI records,
national business registers), from public procurement (TED notices: a supplier "with no
number" is a name a tender notice gave), from EU grants and from annual reports. A
company's "seat" is its legal address (US companies often sit with an agent in Wilmington
or Dover, Delaware, their head office elsewhere).

## Decide

Name **every** candidate that is the **same legal person** as the registrant: usually
one or none; two or more only when the graph holds that same organisation twice (two
records of one name and place, or of the same number).

Evidence, strongest first:
- **Name**: the same name, legal forms aside ("Vodafone GmbH" = "VODAFONE GMBH";
  "Bundesverband X e.V." = "BUNDESVERBAND X EV"); the registrant's acronym and its words;
  a former name in the candidate's aliases; the same name in another language when the
  organisation officially has both (Belgian, Swiss, Finnish bodies).
- **Place**: the same town or postcode as the registrant's head office, at the seat, the
  head office or in tender notices. Same name + same postcode is very strong; same name
  in another town of the same country is weaker (a branch? a namesake?); another country
  needs a reason (a US group registered from its Brussels office is still the US company
  only if the name says it is the group, not "X Belgium").
- **Website**: the candidate's tender-notice website is the registrant's: strong.
- **Wikidata**: the same item supports a match but does **not** prove it (items mix a group
  and its subsidiaries).
- **What it is**: a registrant in "Companies & groups" that is a company fits a company; a
  trade association or NGO fits an association, foundation or "e.V."; a university fits a
  university (often a public body with an LEI).
- **Dates**: a candidate created years after the registrant registered is suspicious,
  unless a rename or re-registration explains it.

**Different**, even if similar:
- the **parent, a subsidiary or a sister**: "Siemens AG" vs "Siemens Energy AG" or
  "Siemens Mobility GmbH"; "Tesla Motors Netherlands B.V." vs "Tesla, Inc."; "Bayer AG"
  vs "Bayer CropScience"; "X Group" vs "X Belgium SA";
- a **national body vs its European federation** and vice versa: "BDI" vs
  "BusinessEurope"; "Fédération française X" vs "European X Federation";
- an **association vs a company of the same brand**: "Verband der X-Industrie" vs
  "X GmbH"; a foundation vs the company that founded it ("Bosch" vs "Robert Bosch
  Stiftung");
- a **namesake** elsewhere: the same words in another country or town with nothing else
  that fits ("Nordic Consulting AB" in Malmö vs a registrant in Stockholm);
- a **branch or EU office** recorded as its own legal person in another country ("X Inc.
  Belgian branch") when the registrant is the company itself, unless the graph's record
  is clearly the same legal person;
- a **department, institute or faculty** of a university vs the university.

### Recurring cases (decide them this way, every time)
- **Exact name (legal forms aside), same postcode or town, nothing against**: *same,
  certain*.
- **Exact name, same country, no place on the candidate's side, distinctive name** (not
  "Consulting Services", "European Association", a surname alone): *same, likely*.
- **Exact name, same country, another town, no other evidence**: *likely* if the name is
  distinctive and there is one such candidate; otherwise *unsure*.
- **Exact name, several candidates of that name**: the ones at the registrant's place, or
  that are visibly one organisation recorded twice (same name and place, one with a
  number and one without): all of them; if they are at different places with different
  numbers: the one at the registrant's place, or *unsure*.
- **A record with no number** (a tender notice's name) of the exact name at the same
  place: *same* (it is the same organisation, seen by a tender notice).
- **Group name vs the parent's legal name** ("Jane Street Group" vs "JANE STREET GROUP,
  LLC"; "Unilever" vs "UNILEVER PLC"): *same* when the legal entity of that name is the
  group's top company and places agree; a subsidiary of that name in another country is
  *different*.
- **Only Wikidata agrees, names differ** (the item is the group): *different*, unless the
  names say the candidate is the registrant.
- **No candidate is it**: `[]`, *certain* when none bears the name, *likely* when a
  near-namesake is plausibly a different body.

## Output

One JSON line per case, in order, to the file you were told:

```
{"case": "lb-123-45", "same": ["A"], "certainty": "certain", "note": "same name, same postcode 40549"}
{"case": "lb-678-90", "same": [], "certainty": "certain", "note": "no candidate bears the name"}
{"case": "lb-111-22", "same": null, "certainty": "unsure", "note": "two GmbH of that name, no place"}
```

`same`: the letters of the candidates that are the registrant (`[]` when none), or
`null` when you cannot tell. `certainty`: `certain`, `likely` or `unsure` (always
`unsure` with `null`). `note`: a few words on what decided it. Label **every** case of
your dossier; don't skip, don't stop early. Don't look anything up outside the dossier.
