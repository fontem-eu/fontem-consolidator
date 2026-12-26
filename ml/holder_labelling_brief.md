# Labelling brief: which company in the graph is this shareholder?

French listed companies print a table of their main shareholders in each
annual report. Each company a table names became a record of its own in the
graph (fontem-api `src/infofin/holders.py`): its name as printed, the listed
company it holds (the **issuer**), and its stakes by date. The labels train
and evaluate the model that links a record to the company it is (SAME_AS).
A wrong link is far worse than a missed one: an honest "unsure" beats a guess.

## Input

A dossier file with blocks like:

```
CASE ho-xxxxxxxx
ISSUER  <listed company> (its annual reports print the table)
HOLDER  "<name as printed>"   also printed: "<other spelling>"; ...
        in the table's group: "<Famille X / Concert Y>"   (when it is a member of one)
        stakes: 2008-12-31 42.8% capital, 49.2% votes; 2009-12-31 ...
  [A] <name> — Company|Fund, <country>; LEI <lei>; register <number>; created <date>; inactive
      also named: <alias>; <alias>
      tie: owns the issuer | director of the issuer | parent of the issuer | twin of one of those |
           2 hops from the issuer | none (found by its name)
      owns <n> companies in the graph; owned by <m>; <k> SAME_AS twins
  [B] ...
```

Candidates are in random order. A candidate's facts come from registers
(GLEIF, INSEE/INPI, other countries'), from AMF threshold notices (those
holding a listed company), and from public procurement.

## Decide

Name **every** candidate that is the **same legal person** as the holder:
usually one or none; two or more only when the graph holds that same company
twice (two records, same name and country, or the same LEI/register number).

Evidence, strongest first:
- **Name**: the same name, legal forms aside ("Financière Agache SA" =
  "FINANCIERE AGACHE"); an acronym and its words ("CNCE" = "Caisse
  Nationale des Caisses d'Epargne", "FFP" = "Société Foncière, Financière et
  de Participations"); a former name in the candidate's aliases.
- **Tie to the issuer**: a candidate that the graph already knows owns the
  issuer, sits on its board or is its parent is very likely the holder when
  the names agree. A tie alone, with another name, is not enough.
- **Country**: a French legal form (SAS, SARL, SCA, SCI, SNC, société civile)
  speaks for France; "GmbH", "Ltd", "Inc", "B.V." for abroad. A holder of a
  French listed company may be from anywhere.
- **Dates**: a candidate created after the stake's date cannot be the holder,
  unless it is the same company renamed (its alias says so).
- **What it is**: an investment firm holding stakes (owns many companies) fits
  a holder named like one ("X Capital", "X Participations", "X Invest").

**Different**, even if similar:
- the **parent, a subsidiary or a sister** of the holder: "AXA" vs "AXA
  Investment Managers", "Crédit Agricole S.A." vs "Crédit Agricole
  Assurances", "Bpifrance Participations" vs "Bpifrance Investissement",
  "Amundi" vs "Amundi Asset Management" vs an Amundi fund;
- **funds and their manager**: "FCPI Innovation 8 géré par X" is a fund, not X;
  "Fonds gérés par X" names several funds: none of the candidates, unless one is
  a fund of exactly that name;
- **the same words, another company**: "SOFINA" (Belgium) vs "SOFINA SAS"
  (a French small firm); "Holding Familiale X" in another family;
- a **namesake** in another country, with no tie to the issuer and nothing
  else that fits;
- the **issuer itself** (its own shares are treasury shares; such a row should
  not be here: `[]`).

A holder the issuer controls (a cross-holding: "Nord-Sumatra Investissements"
in Compagnie de l'Odet's table) is still a company: name the candidate that is
it, as for any other holder. The question is always who the holder is.

### Recurring cases (decide them this way, every time)
- **Exact name (legal form aside), tie to the issuer, nothing against**:
  *same, certain*.
- **Exact name, no tie, one candidate of that name, a French form on both
  sides or a distinctive name**: *same, likely*; *certain* only for a
  distinctive name (not "Holding", "Financière", "Participations" plus a
  common surname).
- **Exact name, no tie, several candidates of that name in different
  countries or with different register numbers**: the one whose country and
  dates fit and that holds stakes; *unsure* if more than one fits.
- **"Groupe X" or "X Group" holder**: the group's top company (the candidate
  named X that owns the others), *likely*; *unsure* when the top company is
  not clear.
- **A family holding** ("Holding Familiale Durand", "Financière Durand"):
  only the candidate of exactly that name; a person or another holding of the
  family is *different*.
- **A State or a public body** ("Etat français", "APE", "Caisse des Dépôts",
  "Bpifrance"): only the candidate that is that body; its funds or
  subsidiaries are *different*.
- **No candidate fits**: `[]`, *certain* when every candidate is clearly
  another company, *likely* otherwise.

## Output

One JSON line per case, in the order of the dossier:

```json
{"case": "ho-xxxxxxxx", "same": ["C"], "certainty": "certain", "note": "same name, owns the issuer per AMF, French SAS"}
{"case": "ho-yyyyyyyy", "same": [], "certainty": "likely", "note": "only the manager and its funds; the holder is one fund"}
{"case": "ho-zzzzzzzz", "same": null, "certainty": "unsure", "note": "two SOFINAs, nothing tells which"}
```

- `same`: the letters of every candidate that is the holder, `[]` for none,
  `null` when unsure.
- `certainty`: `certain` (you would bet on it, for **all** the letters, named
  and not named), `likely`, `unsure`.
- `note`: the deciding evidence, one short sentence.

Do not look anything up outside the dossier.
