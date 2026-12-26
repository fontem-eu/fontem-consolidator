# company-match — model card

Gradient-boosted trees that decide whether two `:Company` nodes are the same
legal entity, from their names and from what their contracts share. Served by
the `ml_company_match` rule (`src/consolidator/rules/company/ml_match.py`);
features, profiles and the tree evaluator live in `src/consolidator/ml/` and
are imported by the training code here, so training and serving compute every
feature with the same function.

## Decisions

| score (strictly above) | action | meaning |
|---|---|---|
| `auto` threshold | assert (through the global auto-merge gate) | no calibration negative scored this high (FP0) |
| `candidate` threshold | `:SAME_AS_CANDIDATE` | 0.1% of calibration negatives score above it (FP0.1) |
| below | nothing | |

Thresholds are per regime: `context` when both companies have contracts,
`name_only` when either has none (a GLEIF record meeting a TED supplier).

The rule abstains — no decision at all — on:

- **identical names** (after folding case, accents, punctuation): the
  same-name problem. The model was neither trained nor calibrated on it, and
  `exact_name_country_match` keeps flagging those pairs as before;
- **dissimilar names** (token-set ratio < 80): every training negative was
  drawn at ≥ 80, so the model has never seen an unrelated name next to a
  shared buyer list, and two suppliers of one hospital must not look like
  one firm to it. 923 real positives (11%) sit below the gate;
- **hard-identifier conflicts** (LEI / VAT / CIK / registration number).

## Features (`FEATURES` in `src/consolidator/ml/features.py`)

- **Name** (16): string similarities on the folded name and its core (legal
  forms and stopwords removed), token overlap, first/last token, containment,
  the fuzzy rule's number guard, core length.
- **Legal form** (3): forms parsed from the name in ~25 EU conventions
  including long forms ("Sabiedrība ar ierobežotu atbildību" = SIA); conflict,
  count of differing forms, holding/SAD flag ("Galp Energia, SGPS, S.A." vs
  "Galp Energia, S.A." have identical cores).
- **Context** (14, NaN when either side has no contracts): shared buyers
  (Jaccard, cosine, count, Adamic-Adar weighted by buyer size), contract NUTS-3
  and NUTS-2 overlap, CPV division and group profile, active years, median
  contract value.

Each company's profile is its 200 most recent contracts; one buyer per
contract. In BASE the buyer location is the buyer's NUTS-3; in the graph it is
the contract's place of performance.

## Data — release v1 (`ml/releases/company-match-v1.json`)

Bytes in MinIO (`s3://ml-datasets/company-match/v1/`, fontem-shared, bucket
versioning on); the manifest in git names every file by sha256.

| file | pairs | labels |
|---|---|---|
| `base-pt-v1.jsonl.gz` | 25,095 | BASE 2024+2025 supplier spellings; same NIF = same entity (legal persons only, valid check digit). Positives: a NIF's two most-used spellings. Negatives: up to five lookalikes per anchor (token-set ≥ 80, same first core token, different NIF) |
| `graph-v1.jsonl.gz` | 31,873 | shared Neo4j: same canonical VAT (positives), different VAT or LEI with a similar name (negatives), pending `SAME_AS_CANDIDATE` pairs with different LEIs |
| `graph-split-v1.jsonl.gz` | 6,074 | synthetic positives: a TED supplier's contracts split in two, one half's name varied (legal form expanded or dropped, typo, address tail, accents). Training only; never in reported recall |

Every pair with context on both sides is also used with one side's contracts
removed, which is how the model learns the `name_only` regime.

## Training and calibration (`python -m ml.train`)

`HistGradientBoostingClassifier` (300 iterations, learning rate 0.05, 31 leaves,
L2 1.0, seed 0), scikit-learn 1.9.1. Thresholds come from out-of-fold scores:
five folds grouped by anchor company, so each pair is scored by a model that
never saw it. The shipped model is then trained on every row.

## Metrics (out-of-fold, real pairs only)

| regime | positives | negatives | recall @ auto | recall @ candidate | ROC AUC |
|---|---|---|---|---|---|
| context | 7,062 | 20,509 | 16.1% | 56.4% | 0.993 |
| name_only | 7,065 | 44,680 | 1.4% | 25.3% | 0.977 |

By source (context regime): BASE Portugal 16.4% / 57.0%; graph same-VAT
pairs (171, from 18 countries) 4.1% / 31.6%.

**Cross-fold check** — thresholds set on four folds, false positives counted
on the fifth: the `auto` threshold let through **2 of 20,509** context
negatives and **2 of 44,680** name-only ones; the `candidate` threshold 20
and 45 (0.1% as designed). "FP0" is the maximum of the negatives we hold, so
it means "about 1 in 10,000", not "never".

## Known limits

- **Portugal-heavy.** 7,062 real positives, 6,891 of them Portuguese; recall
  on other countries' real pairs is a quarter to a half of Portugal's.
- **Label noise sets the auto threshold.** The highest-scoring negatives
  include likely mistyped tax numbers ("Instituto Nacional de Administração,
  I.P." / "…IP" under two NIFs). Labels are kept as recorded, which makes the
  threshold conservative.
- **Corporate families** (holding vs operating company, club vs football SAD,
  regional dealers) are the remaining true hard negatives.
- **Same-name pairs** are out of scope for v1 (see above).

## Retrain and release

```sh
# datasets
python -m ml.build_base_pt  base-pt-v2.jsonl.gz contratos2024.zip contratos2025.zip
NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... python -m ml.build_graph       graph-v2.jsonl.gz
NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... python -m ml.build_graph_split graph-split-v2.jsonl.gz
# train (prints the metrics; writes model + golden predictions)
python -m ml.train src/consolidator/ml/models/company_match_v2.json \
    tests/unit/fixtures/company_match_v2_golden.json *.jsonl.gz
# publish bytes to MinIO, manifest to git
MINIO_ENDPOINT=... MINIO_ACCESS_KEY=... MINIO_SECRET_KEY=... \
    python -m ml.publish 2 ml/releases/company-match-v2.json \
    src/consolidator/ml/models/company_match_v2.json *.jsonl.gz
```

Training dependencies: `ml/requirements.txt` (on top of `requirements.txt`).
The graph builders only read (`READ_ACCESS` sessions).

## Rollout

`CONSOLIDATOR_ML_MATCH_ENABLED` (chart value `mlMatchEnabled`) defaults to
off, because prod renders this chart from main. On in fontem-shared
(gitops#790) and, by the owner's decision, in prod since 2026-11-23 21:40
(fontem-prod-release#220).

## Experiments

`ml/experiments/README.md` records the 2026-11-23 studies: trees against the
rules engine on the same labelled pairs, the same-country-same-name question
(general model with a fair share of such pairs vs a specialist; what a name
borne by one registered company settles), and a rule-by-rule redundancy
verdict.

# company-match v2 — SAME_AS clusters pooled (2026-11-24)

Same rule (`ml_company_match`), switched by `CONSOLIDATOR_ML_MATCH_POOLING` /
chart `mlMatchPooling` (default off: v1 on single nodes). With it on:

- each side is read as its SAME_AS cluster (`src/consolidator/ml/cluster.py`:
  apoc.path.subgraphNodes over :SAME_AS between companies, 3 hops, at most 50
  members, the 200 most recent contracts of the union, every member's
  identifiers);
- members of the entity's cluster are never candidates;
- identifiers are checked across both clusters (`cluster_conflict`, the tiers of
  `find_conflict`): LEI X anywhere in one cluster and LEI Y anywhere in the
  other is two companies, and SAME_AS is transitive;
- names are judged on each node's own spelling and the cluster is searched
  under it; contracts, identifiers and cluster sizes are pooled.
  Features: `FEATURES_V2` = v1's + members / spellings (min, max).

**Why the node's own spelling.** The first v2 judged names on the closest pair
of spellings across both clusters and searched under all of them. Calibrated
honestly — pooled pairs on pooled negatives — it found fewer duplicates than
v1 (30.4% vs 39.8%, head-to-head below): a cluster meeting each lookalike with
its best spelling makes non-matches score higher, and the threshold climbs over
true matches. Pooling what a cluster knows (contracts, identifiers) without
inflating name similarity keeps the gain; single and pooled pairs then share one
calibration per regime.

**Data** (`ml/releases/company-match-v2.json`, MinIO `s3://ml-datasets/company-match/v2/`):
v1's BASE and synthetic files, `base-pt-pooled-v2` (BASE spellings grouped by NIF
into simulated clusters; lookalikes found under every spelling a group holds)
and `graph-pooled-v2` (graph pairs re-read as clusters, plus 2,432 asserted
clusters split in two, training only). VAT negatives need real VATs more than
two edits apart (`ml/vat_check.py`).

**Out-of-fold** (real pairs; `ml.train_v2 --own-spelling --joint-calibration`):

| regime | positives | negatives | recall @FP0 | @FP0.1 | cross-fold FP @auto |
|---|---|---|---|---|---|
| context | 8,930 | 22,068 | 12.0% | 57.8% | 1 |
| name_only | 8,930 | 46,227 | 5.0% | 27.8% | 1 |

**Head-to-head** (`ml/experiments/pooling_v2.py`): 2,455 BASE companies spelled
3+ ways, two spellings linked, the third the candidate; both models retrained
without the company's fold, each at its own thresholds.

| model / what it sees | found | asserted | false assert | false proposal (of 362) |
|---|---|---|---|---|
| v1 / one node (today) | 39.8% | 9.0% | 0 | 6 |
| v2 / the same node | 42.9% | 6.3% | 1* | 5 |
| **v2 / its SAME_AS cluster** | **45.1%** | 8.3% | 1* | 5 |
| v1 / a node with no contracts | 17.5% | 1.2% | 0 | 5 |
| **v2 / its cluster (which has some)** | **38.8%** | **7.3%** | 1* | 5 |

\* "MOP - Multimedia Outdoors Portugal - Publicidade, S.A." / "MOP - Multimédia
Outdoors Portugal - Publicidade, SA" under two NIFs — one firm with a mistyped
NIF (Portugal's register keeps names unique): a label error, not a false match.

The closest-spelling variant on the same cases: cluster 30.4% found / 6.2%
asserted.

## v2, measured the way production runs it (2026-11-24, correction)

The head-to-head above counts only the anchor's turn. In production every
member of a cluster is a node with its own turn in the sweep, and SAME_AS
carries a match to the rest. Counting a duplicate found when ANY member's turn
finds it, and every member's search for false positives (same 2,455 companies,
`pooling_v2.py`, rows "every member"):

| | found | asserted | false assert | false proposals (of 669) |
|---|---|---|---|---|
| v1, each member alone | 56.4% | 14.9% | 0 | 11 |
| v2, each member with the cluster pooled | 59.5% | 14.3% | 1* | 11 |

So v2's recall gain in production is ~3 points, not the 5–21 the anchor-only
table suggests; the release note of fontem-prod-release#223 overstated it. v2
also vetoes joins across clusters with different identifiers and stops
re-proposing pairs already joined (290 of 380 v1 decisions in a 1,800-company
shared sample).

**Comparing the candidate with every wording in the cluster** (owner's idea,
2026-11-24) already happens through the members' own turns — it is what takes
v1 from 39.8% (anchor only) to 56.4%. Built into the features it only loses,
because the closest of several spellings raises lookalikes as much as matches
(anchor-only head-to-head, joint calibration; `--both-names` / `--search-all`):

| names judged on | node with contracts | node without, cluster has some |
|---|---|---|
| own spelling (shipped v2) | 45.1% | 38.8% |
| closest spelling | 35.3% | 31.8% |
| own + closest side by side (56 features) | 39.0% | 34.0% |

Searching under every spelling changes no recall here; it only adds lookalikes.

# company-match v4 — wide context, hand-labelled in 21 countries (2026-11-25)

Same rule (`ml_company_match`), selected when pooling AND `CONSOLIDATOR_ML_MATCH_WIDE`
(chart `mlMatchWide`, default off) are on. v1 and v2 learnt almost everything
from Portugal (BASE, labelled by NIF); v4 is trained and measured country by
country.

## What it reads (`src/consolidator/ml/context.py`)

Each side is its SAME_AS cluster (as v2) with everything the graph knows:
contracts (buyer, place, CPV, year, value, **title, procedure, tenders
received, framework / EU-funded / single-bidder flags, the other winners of
the same contract**), the tenders it bid on without winning (`:BID_ON`), and
the register: seat NUTS-3, Wikidata item, postal code, city, legal-form code,
identifiers. The rule and every dataset builder use this one read.

## Features (`FEATURES_V4` = v2's 37 + 25)

| group | features |
|---|---|
| names | initials_match (CGD / Caixa Geral de Depósitos), glued_ratio, len_ratio, **joint_sides** (sides naming a joint bid: `src/consolidator/joint_bids.py`, the rules' own test), **branch_sides** (oddział, sucursal, Zweigniederlassung, organizační složka …) |
| register | seat_in_places (a GLEIF seat among the other side's contract places), wiki_same, wiki_conflict |
| what they sell | title_char3_jac, title_word_jac, title_word_cos (contract titles, any language) , proc_cos |
| how they win, at what price | tenders_gap, framework_gap, eu_gap, single_gap, value_overlap (log-value ranges), contracts_min / max |
| when | first_year_gap, last_year_gap |
| who with | partner_jac, partner_shared, co_awarded (one side won a contract together with the other: a consortium), tender_shared |

Missing on either side is NaN ("unknown"), never 0.

**Deliberately not features:** seat, postal code, city, legal-form code and
listing compared across both sides, and counts of identifiers. Only GLEIF
carries those, two GLEIF records hold two LEIs, and the rule vetoes an
identifier conflict before it scores — in the training data they appeared only
on identifier-labelled negatives, where they would have taught "both sides
registered → different". Feature selection (permutation importance,
country-weighted, `--select`) was measured and not used: it kept 43 of 62 and
lost recall everywhere (round 1: non-PT 19.1% → 15.4%, PT 66.0% → 60.4%).

## Data (`ml/releases/company-match-v4.json`, MinIO `s3://ml-datasets/company-match/v4/`)

| file | rows | what |
|---|---|---|
| `base-pt-v4` / `base-pt-pooled-v4` | 25,098 / 20,206 | BASE Portugal as v2, rebuilt with the wide context (titles, procedure, bidders, framework, PRR funds, co-winners, losing bids) |
| `hand-labels-v4` | 4,299 | fontem-prod (read-only), 21 countries × ~100 pairs × 2 rounds + hidden controls; one verdict per pair |

**Hand labels** (`ml/build_label_set.py` → dossiers → labellers →
`ml/merge_labels.py`; brief: `ml/labelling_brief.md`). Each pair is an anchor
(a TED supplier with contracts, or a GLEIF record) and a full-text lookalike —
the rule's own retrieval — both read as clusters and shown as a dossier
(names, register line, contracts, buyers, sectors, places, titles, partners).
Round 1 drew similar / same-name / loose names 60/20/20; round 2 only
*similar* (the model's domain: token-set ≥ 80, not the same folded name),
excluding round-1 pairs. At most 5 labelled pairs per record ("B&V" came back
for 25 anchors). Labelled blind, one labeller per country; *unsure* is dropped,
*likely* trains but never sets a threshold.

| | same | different | unsure |
|---|---|---|---|
| similar (in domain) | 740 | 2,502 | 118 |
| same name (fuzzy's) | 234 | 13 | 26 |
| loose (outside domain) | 7 | 411 | 2 |

146 round-1 pairs (joint bids, branches, changed legal forms) were relabelled
once the brief settled those cases; 133 kept their verdict.

**Labeller accuracy on hidden controls** (identifier truth, identifiers removed
from the dossier): 227 of 231 decided correctly (98.3%), 2 unsure. The 4 misses
are cases a dossier cannot settle: two renames (Teijo-Talot → OnWood, KW-Component →
Woodcomp Modules), a changed
legal form, and an LEI shared by Norit Nederland and Norit Germany. 13 controls
joined by `successor_lei_match` were excluded — see Findings.

**Not used:**
- *synthetic splits* (`ml/build_wide_split.py`, one supplier's contracts split
  in two): they taught "shared contracts → same", which a joint bid and its
  member also satisfy;
- *identifier-labelled negatives* (6,168 lookalikes with conflicting VATs /
  LEIs, `auto.jsonl` of each round, kept in MinIO `company-match/v4/` but not
  in the release): nearly all are two GLEIF records, neither with contracts,
  and all *different* — they taught "no contracts on either side → different"
  (two register records of "Lippmann GmbH Elektroinstallation und / &
  Anlagenbau" scored 0.05). The rule vetoes such pairs before scoring anyway.

## Training (`python -m ml.train_v4`)

Countries are weighted: a country's total weight grows as its rows^0.45
(`ALPHA`). Every pair with contracts is also scored with one side's contracts
hidden (as v1/v2) and with **both** sides' hidden (`MASK_BOTH`): two register
records have none, and otherwise no positive in the data looks like that.
Thresholds per regime from out-of-fold scores of reliable negatives (NIF,
*certain* hand labels).

Ablations (out-of-fold, same folds; found / asserted at the thresholds each
variant would ship with):

| variant | non-PT found | non-PT asserted | PT found | PT asserted |
|---|---|---|---|---|
| every country equal (α 0), with synthetic | 13.6% | 1.8% | 48.7% | 10.1% |
| α 0, no synthetic | 20.9% | 2.6% | 54.5% | 12.3% |
| rows equal (α 1) | 12.5% | 0.4% | 67.6% | 11.4% |
| α 0.3 (final data) | 17.6% | 2.4% | 54.0% | 12.4% |
| **α 0.45 (final data, shipped)** | **17.0%** | **1.8%** | **61.1%** | **12.9%** |
| α 0.6 (final data) | 15.0% | 0.9% | 62.1% | 11.1% |
| α 0.45, identifier negatives dropped | 23.4% | 3.0% | 61.8% | 15.5% |
| **… and both sides masked (shipped)** | **21.4%** | **3.1%** | **58.2%** | **14.1%** |
| no hand labels (round 1) | non-PT AUC 0.900 vs 0.948 | | | |
| half the hand labels (round 1) | non-PT AUC 0.934 vs 0.948 | | | |

## Metrics (out-of-fold, real pairs, each model at its own thresholds)

| | non-PT found | non-PT asserted | PT found | PT asserted | false assertions | false proposals |
|---|---|---|---|---|---|---|
| **v4** | **21.4%** | **3.1%** | **58.2%** | 14.1% | 0 | 20 (of 19,078 PT + 2,115 others) |
| v2 | 9.6% | 0.6% | 60.9%* | 13.1%* | 0 | 3 |
| v1 | 7.8% | 0.1% | 58.0%* | 14.4%* | 0 | 8 |

\* in-sample (v1 and v2 were trained on these BASE rows); v2's own
out-of-fold figure is 57.8%. Non-PT: 705 hand-labelled duplicate pairs in 20
countries. Thresholds: context 0.99778 / 0.98592, name-only 0.99929 / 0.98853.

Per country, found / asserted (%):

| | pairs same / diff | v4 | v2 | v1 |
|---|---|---|---|---|
| AUT | 22 / 114 | 18.2 / 0 | 4.5 / 0 | 0 / 0 |
| BEL | 43 / 92 | 18.6 / 0 | 9.3 / 0 | 7 / 0 |
| BGR | 76 / 80 | 27.6 / 6.6 | 9.2 / 1.3 | 6.6 / 0 |
| CZE | 27 / 122 | 22.2 / 0 | 7.4 / 0 | 0 / 0 |
| DEU | 33 / 91 | 27.3 / 0 | 3 / 0 | 3 / 0 |
| DNK | 41 / 94 | 31.7 / 2.4 | 9.8 / 0 | 4.9 / 0 |
| ESP | 44 / 107 | 25 / 0 | 9.1 / 2.3 | 9.1 / 0 |
| FIN | 24 / 121 | 4.2 / 0 | 0 / 0 | 0 / 0 |
| FRA | 26 / 88 | 11.5 / 0 | 11.5 / 0 | 11.5 / 0 |
| GBR | 18 / 125 | 5.6 / 0 | 0 / 0 | 0 / 0 |
| GRC | 77 / 78 | 16.9 / 2.6 | 7.8 / 0 | 14.3 / 0 |
| HUN | 3 / 153 | 0 / 0 | 0 / 0 | 0 / 0 |
| IRL | 32 / 111 | 9.4 / 0 | 6.2 / 0 | 0 / 0 |
| ITA | 34 / 96 | 14.7 / 5.9 | 11.8 / 0 | 11.8 / 0 |
| LTU | 47 / 100 | 34 / 8.5 | 21.3 / 2.1 | 21.3 / 0 |
| LVA | 19 / 133 | 31.6 / 5.3 | 21.1 / 0 | 15.8 / 0 |
| NLD | 23 / 86 | 17.4 / 0 | 4.3 / 0 | 4.3 / 0 |
| POL | 75 / 75 | 22.7 / 9.3 | 10.7 / 1.3 | 8 / 1.3 |
| PRT (BASE) | 8,981 / 19,078 | 58.2 / 14.1 | 60.9* / 13.1* | 58.0* / 14.4* |
| ROU | 30 / 122 | 30 / 0 | 23.3 / 0 | 6.7 / 0 |
| SWE | 11 / 127 | 9.1 / 0 | 0 / 0 | 0 / 0 |

v4 finds at least as many as v2 in each of the 20 countries outside Portugal.
Negatives counted are the reliable ones (NIF, *certain*); per-country samples
are small, so read single countries as direction, not level.

## Read-only dry run on fontem-shared (2026-11-25)

The rule's own retrieval and scoring (READ_ACCESS sessions, nothing written)
on 1,778 shared companies, v2 and v4 on the same sample:

| | proposals | assertions | p50 / p99 per company |
|---|---|---|---|
| v2 | 39 | 0 | 14 / 35 ms |
| v4 | 64 | 11 | 16 / 43 ms |

Assertions, read one by one: GE Medical Systems Polska ×2, Servier Polska
Services, Boston Scientific SAS / BOSTON SCIENTIFICS SAS, SNEF / SNEF SA,
(A.) Frauenrath Bauunternehmen GmbH, Paul Hartmann Polska, DANKUB, Gjensidige
Forsikring's Swedish branch, Studio Tecnico Chirilli, and "1. Przedsiębiorstwo
Robót Drogowo-Mostowych" — a generic name, but its one contract (the Kurzeszyn
bypass, Łódź region, 2020) sits in the other side's region and years. v4 also
proposes typos and legal forms written out (InterTIM, Hologic Iberia, Lippmann,
Abbott Medical, Accord Healthcare). Wrong or doubtful proposals seen:
"Městská část Praha 15" / "Praha 1" (two districts), "VICTORIA" / "VICTORIA
SAS" (generic), "A. Frauenrath … GmbH" / "… GmbH & Co. KG" (a KG is not its
general partner). v2 decisions v4 does not make: lot-prefixed "Część 1–7
DEEP-WATER (Lider konsorcjum)" and two typos (Marazzato, Ferronerie).

## Findings for the owner (not changed here)

- **`successor_lei_match` writes SAME_AS between different legal entities.**
  GLEIF's successor field records mergers and takeovers: Cattolica → Genertel,
  Vianini → Domus Italia, Marsh Investments → Mercer Global Investments,
  RFO II GmbH & Co. KG → RFO II GmbH, Nytorget Capital → Vidar Ventures. A
  successor is "what became of it", not "the same company".
- **`exact_lei_match` copied onto a subsidiary.** "Norit Germany GmbH" carries
  Norit Nederland B.V.'s LEI, register line and seat (a TED notice that gave the
  parent's identifier); the edge joins two companies.

## Known limits

- Thresholds are pooled across countries and dominated by Portugal's 19,078
  NIF negatives; outside Portugal no model proposes a single reliable negative,
  so the thresholds are stricter there than those countries' pairs need. 2,115
  non-PT reliable negatives cannot resolve a 0.1% false-positive rate.
- Joint bids against their own members are the hardest negatives (the
  highest-scoring ones: "Blaguss Reisen, ÖBB Postbus" / "Blaguss Reisen").
- Units of one company named by town ("Meira Nova Oy Oulu" / "… Länsi-Suomi")
  are under-found.
- Identical names stay with the fuzzy rule (94% of hand-labelled same-name
  pairs are one company).
- Name-only pairs differing by a number ("Praha 15" / "Praha 1") can still be
  proposed; `num_conflict` is a feature, not a veto.
- "GmbH & Co. KG" / "sp. k." against its general partner: labellers split on
  it (buyers drop "& Co. KG"); v4 proposes some, asserts none seen.

## Retrain and release

```sh
# label sets (fontem-prod, read-only); dossiers go to the labellers
NEO4J_URI=... python -m ml.build_label_set labels_v1 --per-country 100 --controls 16
NEO4J_URI=... python -m ml.build_label_set labels_v2 --per-country 100 --controls 4 \
    --strata similar=1 --seed 74 --anchors-per-pair 10 --exclude labels_v1/pairs.jsonl,labels_v1/auto.jsonl
python -m ml.merge_labels hand-labels-v4.jsonl.gz --pairs labels_v1/pairs.jsonl labels_v2/pairs.jsonl \
    --verdicts labels_v1/labels_*.jsonl labels_v1/relabel_v1.jsonl labels_v2/labels_*.jsonl
python -m ml.train_v4 src/consolidator/ml/models/company_match_v4.json \
    tests/unit/fixtures/company_match_v4_golden.json report.json \
    --base base-pt-v4.jsonl.gz base-pt-pooled-v4.jsonl.gz \
    --labels hand-labels-v4.jsonl.gz
MINIO_ENDPOINT=... python -m ml.publish 4 ml/releases/company-match-v4.json \
    src/consolidator/ml/models/company_match_v4.json base-pt-v4.jsonl.gz \
    base-pt-pooled-v4.jsonl.gz hand-labels-v4.jsonl.gz
```

## Label corrections and recalibration (2026-12-21)

The automatic line (FP0) is the score of the highest reliable negative, so one
wrong label moves it for every country. It did: the top negative was "Leaseplan
Portugal, Lda." / "Lease Plan Portugal, Lda", labelled two companies by NIF. The
second NIF is a surveying firm's (its 2012-2014 BASE contracts are cartography);
BASE writes it beside Lease Plan's name on two car leases.

The 66 highest-scoring Portuguese negatives (130 NIFs) were checked against VIES
and every BASE contract under each number. `label_corrections.json` holds the
nine that are conclusively one firm, with the reason: an unrelated holder of the
number, or an invalid number at most 3 digits off with the same name and no buyer
of its own. An invalid number alone corrects nothing (closed firms are invalid
too), nor does a number held by a company of the same group.

`python -m ml.train_v4 --recalibrate` keeps the shipped trees and redraws the
lines on the corrected labels (out of fold, found / asserted):

| | outside Portugal | Portugal | false among reliable negatives |
|---|---|---|---|
| before | 21.4% / 3.1% | 58.2% / 14.1% | 0 asserted, 20 proposed of 21,193 |
| **recalibrated** | **23.8% / 6.8%** | **62.0% / 30.4%** | 0 asserted, 20 proposed of 21,176 |

A full retrain on the corrected labels asserted as much (7.1% / 28.3%) and found
less (18.9% / 56.7%), and the check below was made on the shipped trees' scores,
so the trees stay.

**Checked on prod's own pairs.** 471 random pairs prod proposed in the week to
2026-12-21 and would assert at the new line were read one by one (names, places,
numbers; one reader, not blind). About 5% of the first 150 were two companies: a
company and the partnership it runs, or a consortium and a member. The rule now
proposes such pairs instead (`two_companies_by_name`), and the place guard
already did for namesakes in different towns. With all three, 419 of the 471
would be asserted and 2 of those are wrong (0.5%; 95% interval 0.06-1.7%).

The line still rests on one pair (the next highest negative). Redrawing the
negatives at random moves Portugal's asserted share between 14% and 34%, so read
it as an order of magnitude.

## A language model beside the trees (2026-12-21/22; experiment, nothing shipped)

The owner asked whether a fine-tuned multilingual transformer reads pairs
better than the trees. It reads the names and contract titles as text
(`src/consolidator/ml/pair_text.py`): no identifier, and numbers or e-mail addresses typed into
a name are taken out. Trained on rented GPUs (`ml/gpu/verda.py`,
`ml/gpu/train_encoder.py`), compared on the same pairs (`ml/compare_encoder.py`,
`ml/experiments/either_model.py`).

**Three things changed how every model is measured:**
- *Folds by connected records* (`train_v4.component_folds`): by side A alone,
  55% of Portugal's B sides also sat in another fold. Like for like, the trees
  find 14.0% / 46.9% of matches (outside Portugal / in it), not 18.9 / 56.7.
- *Portuguese non-matches must be two firms on the VAT register*
  (`--holders`, `ml/nif_holders.py`): of the 100 highest-scoring BASE
  "different" pairs, about half had an invalid number or one held by an
  unrelated firm. 10,502 of 19,715 are shown to be two firms; the rest are
  left out. Only then do real namesakes draw the lines.
- *Pairs held for review do not draw the automatic line*: different legal
  forms, a consortium, and now names numbered apart ("Juvex III" / "IV",
  `numbers_differ`), which drew it once the labels were clean.

**Data added:** 960 hand labels of round 3, drawn by the trees' score in 29
countries (`build_label_set --score-bands`; the labelling agents of 19
countries were stopped by a safeguard, so 10 countries hold them); 209 pairs
from the 35 company groups checked against the registers; ~8,000 matches and
as many lookalikes from names written beside one VAT number
(`ml/build_name_variants.py`, used in the "all" variants).

**Results** (strict folds, clean labels; found = past the candidate line,
asserted = past the automatic one; outside Portugal, the same 1,228 matches
and 2,563 reliable non-matches for every row; 95% bootstrap intervals with the
lines fixed):

| model (size), trained on | AUC | found | asserted |
|---|---|---|---|
| trees (v4 recipe), hand labels | 0.948 | 14.6% (11.2-18.3) | 7.8% (5.4-10.8) |
| trees, + name pairs | 0.949 | 10.8% (8.0-14.0) | 4.8% (3.0-7.0) |
| E5 base (0.28B), + name pairs | 0.974 | 18.3% | 6.4% |
| E5 large (0.56B), + name pairs | 0.975 | 34.0% | 12.3% |
| XLM-R base (0.28B), + name pairs | 0.976 | 29.0% | 2.5% |
| mDeBERTa base (0.28B), + name pairs | 0.983 | 38.4% (32.5-44.6) | 6.3% (3.9-8.9) |
| **mDeBERTa base, hand labels** | **0.979** | **51.3% (44.4-57.8)** | **11.5% (8.2-15.1)** |

In Portugal mDeBERTa (hand labels) finds 62.6% and asserts 25.7%, the trees
55.5% and 40.1%: the encoder proposes more and asserts less there.

- *Name pairs rank slightly better and do worse at the lines*, for the trees
  and mDeBERTa alike: they lift the few namesakes that draw the lines.
- *Size did not pay*: the large E5 is twice as slow on a CPU for no better
  ranking.
- *Score in full precision*: in bfloat16 the top 5,000 took 13 distinct values
  and the lines tied (the first two runs' lines are void and left out).

**Assert when either model is past its automatic line, propose when either
is past its candidate line** (trees + mDeBERTa on hand labels): outside
Portugal 58.7% found and 18.7% asserted, in Portugal 79.7% and 52.5% (with
the name-pair mDeBERTa: 43.1 / 10.5 and 76.3 / 48.8). Lines drawn on every
negative let none through by construction. Drawn on one half of them (by fold
parity) and counted on the other, the automatic line let 3 of 1,024 and 0 of
1,539 non-matches through abroad, 3 of 4,160 and 0 of 6,134 in Portugal; five
of the six were the encoder's. The candidate line let through 5 + 2 abroad
and 7 + 4 in Portugal. The automatic line rests on the one or two highest
negatives: with the lines drawn on one half, the share asserted abroad was
41.4%, and 18.8% with the other half. Expect one to three false assertions per
thousand non-matches until a prod sample is read.

**Model kept:** mDeBERTa base trained on every hand label, 3 epochs, max 192
tokens, fp16 (557 MB, sha256 `9c248726…94c7`). **Release
`ml/releases/company-match-encoder-v1.json`** (MinIO
`s3://ml-datasets/company-match-encoder/v1/`): the four final models
(`mdeberta-base-labels/` is the one kept; `mdeberta-base-all/`, `e5-base-all/`,
`e5-large-all/`), every valid out-of-fold score file (`oof/`, rows in the order
of the `encoder-pairs-*` files; the trees' as `.npy`), round 3's labels, the
register-checked group pairs, the name pairs, the VIES answers and the exported
pair text. Its
lines come from the out-of-fold scores (logits; context: auto 7.890,
candidate 7.502; name_only: 7.971 / 7.597), as the trees' do. Serving cost:
measured on the production iGPUs, below.

**Cost:** three Verda sessions, about €10 of GPU time: an L40S (the first
delete call did nothing, so it ran past its jobs), then 2.2 h and 1.2 h on an
A100 40GB at $1.73/h (815 pairs/s training a base model, 403 for mDeBERTa).

### Served on the iGPU (2026-12-22; measured, not in the rule)

The production nodes (cluster-node-3-prod, cluster-node-4) are each an Intel
Core Ultra 5 225H with Arc graphics, exposed to pods by the Intel GPU plugin
(gitops `infra/intel-gpu-plugin.yaml`; node-3 since gitops #927). The models run
in OpenVINO 2026.5.1 (image `openvino/ubuntu24_runtime:2026.5.1`, which carries
Intel's GPU runtime):

- `ml/igpu/convert.py` converts a final model to OpenVINO IR (fp16 weights, 576 MB)
  through `torch.export` (torch 2.16 has no `torch.jit.trace`). It also scores a
  sample with torch in fp32, exactly as `ml/gpu/train_encoder.py` does.
- `ml/igpu/bench.py` scores the same pairs with the plain `tokenizers` library and
  the IR, and measures speed and memory (`ml/igpu/run.sh`, `ml/igpu/bench-pod.yaml`).
- The sample is 800 pairs near the lines and 400 random ones (pairs counted both
  orders round, as trained). Speed is in batches of at most 4 pairs.

| model, device (node-4) | one pair, p50 / p95 | pairs a second | memory: process + GPU | against torch fp32 |
|---|---|---|---|---|
| mDeBERTa, iGPU fp16 | 22.5 / 35.6 ms | 65 | 0.5 + 1.0 GiB | largest gap 0.11 logit; 2-3 of 800 near-line pairs cross a candidate line, none an automatic one |
| mDeBERTa, iGPU fp32 | 40.4 / 70.7 ms | 28 | 1.5 + 2.5 GiB | exact |
| mDeBERTa, CPU 4 threads | 121 / 221 ms | 8.2 | 1.9 GiB | exact |
| E5 base, iGPU fp16 | 11.4 / 16.3 ms | 152 | 0.5 + 0.8 GiB | largest gap 0.03; 2 cross a candidate line |
| E5 base, iGPU fp32 | 24.9 / 43.2 ms | 51 | 1.5 + 1.8 GiB | exact |
| E5 base, CPU 4 threads | 96 / 172 ms | 9.5 | 1.3 GiB | exact |

- **node-3 matches node-4:** mDeBERTa fp16 gives the same scores at 25.0 / 40.7 ms and 53 pairs a second. node-3 also carries an etcd member and is the busier machine.
- **The batch size sets the memory.** At batch 32, mDeBERTa fp16 took 5.0 GiB of GPU memory for 4% more speed than batch 4. On an iGPU that memory comes out of the node's RAM and the pod's cgroup. fp32 at batch 32 was OOM-killed at 6 GiB.
- **The earlier CPU estimate was too high.** About 0.5 s a pair with torch; OpenVINO on 4 threads takes 0.12 s.
- **Daily load.** The trees propose 9,668-150,460 pairs a day. mDeBERTa on one iGPU covers that in 2.5-39 minutes in fp16, or 6-90 minutes in fp32. Four CPU threads would need 20 minutes to 5 hours.
- **Memory is the constraint, not speed.** node-4's memory requests stood at 96% (about 2.4 GiB free), node-3's at 71%, but node-3 uses 84% of its RAM.

### Serving in shadow (2026-12-22; the owner chose fp16)

- **Server:** `src/encoder/` (image `Dockerfile.encoder`, built by CI when it
  changes) answers `POST /score` with a score a pair, the model's name and its
  lines. It is the standard library over OpenVINO, with one lock for the
  device and chunks of at most 4 pairs. Before it listens it checks the model
  directory against `model.json`, and `model.json` against the sha256 the
  deployment pins.
- **Model:** release `ml/releases/company-match-encoder-openvino-v1.json`
  (MinIO `s3://ml-datasets/company-match-encoder-openvino/v1/`): the IR of
  `mdeberta-base-labels`, its tokenizer and `model.json`, which holds the
  lines and the sha256 of the other three. The pods read a copy from a
  read-only NFS volume.
- **Client:** with `mlEncoderUrl` set, `ml_company_match` sends an entity's
  candidates in one request (text from `src/consolidator/ml/pair_text.py`,
  the function the training text came from). It records the score and what
  the encoder would do in the decision's details. Every pair where either
  model acts also gets a row in `consolidation.encoder_shadow`, pruned with
  the decision log. The trees still decide alone. Failures cost nothing: a
  timeout (3 s), an error or an odd answer means "no opinion", and the client
  waits a minute before it asks again.
- **Checked through the server**, CPU, 1,200 sample pairs
  (`ml/igpu/check_served.py`): largest gap to torch fp32 0.0013, no pair
  crosses a line. The same check runs against the deployed pods.

### The served model's own lines, and either model decides (2026-12-22)

**The first lines did not fit the served model.** They came from the five
fold models' out-of-fold scores, which reach 8.13. The served model is the
final one, trained on every label, and its scores stop at 7.82 (torch fp32
too). So in shadow it never asserted, and its candidate line at 7.502 passed
pairs it was never meant to. The fold models were not kept.

**New lines, from pairs the final model never saw** (`ml/build_encoder_lines.py`):
- **Drawn:** 6,000 random prod companies; the rule itself found their
  candidates and asked the encoder. 45,975 pairs; 14,669 after the identifier
  vetoes.
- **Read:** 360 pairs, drawn by the encoder's score band and labelled by hand
  from the dossiers, blind to scores, under `ml/labelling_brief.md`. 297
  same, 27 different, 36 unsure. They are in MinIO as `encoder-lines-labels-v1`
  (release `company-match-encoder-openvino` 1.1).

| encoder score | pairs in the pool | read | same | different | unsure |
|---|---|---|---|---|---|
| above 7.78 | 92 | 50 | 48 | 0 | 2 |
| 7.74-7.78 | 294 | 50 | 47 | 0 | 3 |
| 7.70-7.74 | 404 | 50 | 47 | 0 | 3 |
| 7.65-7.70 | 410 | 45 | 39 | 1 | 5 |
| 7.60-7.65 | 246 | 40 | 32 | 0 | 8 |
| 7.50-7.60 | 321 | 40 | 29 | 3 | 8 |
| 7.35-7.50 | 266 | 35 | 28 | 5 | 2 |
| 7.00-7.35 | 315 | 25 | 20 | 4 | 1 |
| 5.00-7.00 | 546 | 15 | 7 | 4 | 4 |
| below 5 | 11,775 | 10 | 0 | 10 | 0 |

- **Context lines: assert above 7.70, propose above 7.60.**
  - No non-match above 7.70 (142 decided pairs). The 95% bound on the error
    rate is 2.1%, or 5.6% if every unsure pair were wrong.
  - Weighted back to the pool, the pairs above 7.60 hold 0.08% of all
    non-matches, inside the old FP0.1 definition. Above 7.50 they hold 0.33%.
- **Name-only lines: 7.78 / 7.69.** Only 36 name-only pairs were read, too
  few for lines of their own, so these keep the cross-validation's offset over
  context (+0.08 / +0.09).
- **The encoder's errors** sat between 7.50 and 7.70: two firms sharing a name
  in different trades, a sole trader and the company founded later, a parent
  and its subsidiary, and a grouping beside one of its members.
- **The trees** (recalibrated lines, #531) made none on this sample: 10
  assertions and 47 proposals, all the same company.

**Either model decides** (owner, 2026-12-22; `mlEncoderDecides`). A pair is
asserted if the trees or the encoder is past its automatic line, and proposed
if either is past its candidate line. The identifier vetoes and the
two-companies holds bind both models. Without an answer from the encoder, the
trees decide alone. On the 14,669 pairs, before holds:

| | trees alone | either model |
|---|---|---|
| asserted | 93 | 785 |
| proposed | 371 | 781 |

Of the asserted pairs read, 134 are the same company, 0 different and 8 unsure.
Of the proposed ones, 86 are the same and 1 different.
- **Volume:** scaled to prod, that is about 0.13 new assertions per company
  per rotation until the backlog is joined.
- **Cost:** the encoder is not asked about vetoed pairs, which were 68% of
  the pool.

# company-same-name — model card (v1, shipped off)

The counterpart for the pairs company-match abstains on: two names that fold to
one string. Rule `ml_same_name_match` (`src/consolidator/rules/company/ml_same_name.py`),
flag `CONSOLIDATOR_ML_SAME_NAME_ENABLED` / chart `mlSameNameEnabled`, **off
everywhere** — it did not meet the bar company-match met (below).

**Features**: the company-match features (the name part is constant here) plus
four population features (`src/consolidator/ml/population.py`): how many OTHER
nodes in the country bear the name, their distinct register-issued identities
and VATs, and how many won contracts. The pair itself is excluded — counted in,
its own two identifiers would label every non-match.

**Data** (`ml/releases/company-same-name-v1.json`, MinIO
`s3://ml-datasets/company-same-name/v1/`; `python -m ml.build_same_name`, read-only
against prod in gmr_id prefix pages): 20,820 pairs — graph pairs labelled by
VAT (3,388 different / 6 same), LEI (6,314 GLEIF homonyms / 2), BASE 2020–2026 by
NIF (452 / 4,257), and 6,400 synthetic splits. A VAT labels a pair only when both
numbers pass their country's check digits (`ml/vat_check.py`: Spain's ES300…
codes and Poland's PL0000… court numbers fill VAT fields next to real CIFs and
NIPs — Medela, GE Healthcare, HORIBA, Edwards) and differ by more than two edits.

**Results** (out-of-fold, grouped by name, real pairs):

| regime | recall @FP0 | @FP0.1 | cross-fold FP @auto |
|---|---|---|---|
| context | 8.3% | 11.3% | 1 / 3,803 |
| name_only | 0.2% | 2.2% | 1 / 10,155 |

**Why it stays off.** The highest-scoring "different" pairs are mostly one firm
under two identifiers — identical names, the same buyers and regions, no other
namesake: "Mário Reis Pereira, Lda." under two NIFs (Portugal's register keeps
firm names unique), "PALVIDAS, Transp. de Doentes", a sole trader under two IČO.
In the same-name band identifier labels are noise exactly where FP0 is set, so
the threshold sits above pairs that are right and recall collapses. Clean
same-name negatives need register facts (KRS, Handelsregister, RNPC loads with
`registered_as`), not identifiers typed into notices. Train again on those.

**The rule it would replace.** fuzzy_name_same_country's same-name path
(#417–#425, in prod since 2026-11-23 09:33) on prod's 474 Portuguese assertions
of the week before 22:00 that day: 362 join names BASE gives one and the same
NIF, none join names with different single NIFs, 59 carry names big suppliers
appear under with mistyped NIFs (B. Braun, Medtronic, Roche — one firm each), 53
are not in BASE. No provable false merge.

# contract-cover — model card (v1, 2026-11-26)

Which BASE (Portugal) procedure, if any, is the same procurement as a TED
procedure: the matcher behind `(:Contract {source:'base-pt'})-[:COVERED_BY]->(:Contract)`,
which every aggregate reads to count the pair once (gitops
`docs/roadmap/base-pt-ingest.md`, phases 7–8). Code: `src/consolidator/cover/`;
job: `python -m src.consolidator.cover [--write]`; review queue:
`/cover-candidates`.

## Unit and candidates (`cover/features.py`)

A TED `:Contract` is a procedure; BASE has one record per contract (lot),
grouped by `source_procedure_id`. The matcher compares a TED procedure with a
BASE procedure **of the same buyer NIF** (the TED buyer's `national_id`, or a
legacy SAME_AS neighbour's). A BASE procedure is a candidate when any of its
contracts is signed 540 days before to 120 days after the TED award notice
and something ties the pair: a value within ±40% (total, one lot or the base
price), a winner (VAT, or token-set name ≥ 85), a shared reference number in
the titles, or title words (Jaccard ≥ 0.25). The best 12 per TED procedure by
a cheap hint are kept. On the 2026-11-25 extracts the strongest candidate
(value to the euro and the winner) ranks first for 98.6% of the TED
procedures that have one; 4% of TED procedures have no candidate.

## Features (49, `FEATURES`)

| group | features |
|---|---|
| value | log ratios to the TED value of the BASE total, the nearest lot, the lots the TED winners won, the base price, the effective price; TED estimate vs base price; payable value; exact to the euro |
| dates | TED award notice minus first / last signing, portal publication, award decision; last TED notice; spread of the signings |
| winners | VAT agreement / conflict, a TED winner among the BASE losing bidders, best name similarity, share of either side's winners matched, counts, natural person |
| titles | char-3-gram and word Jaccard, shared / conflicting reference numbers, containment |
| classification | CPV and NUTS prefix, procedure type, direct award, framework call-off, framework flags, tenders, lots, TED modification-only |
| competition | candidates per TED procedure and per BASE procedure, the pair's value and title rank among them, gap to the next-best value, the buyer's TED procedures within a year |

A buyer signs the same annual contract for the same value with the same
winner year after year, so the evidence is often "the best of several
near-misses": the competition features carry it. Missing is NaN.

## Data (`ml/releases/contract-cover-v1.json`, MinIO `s3://ml-datasets/contract-cover/v1/`)

BASE: the 2012–2026 bulk files through the loader's own functions
(`ml/build_cover_base.py`, 2,299,869 contracts); TED: every current
contract of a Portuguese buyer in fontem-prod, read-only (`ml/dump_cover_ted.py`,
49,200). Candidates: `ml/build_cover_pairs.py` — 433,266 pairs, 44,459 TED
procedures in 1,516 buyers (TED buyers without a NIF get one by name here
only; production matches them once the authority rules join their buyer).

Hand labels (`ml/cover_labelling_brief.md`, `ml/cover_dossiers.py`): one TED
procedure with its best 4 candidates and one from ranks 5–12, letters
shuffled; the labeller names the same-procurement candidates, none, or is
unsure. Round 1 drew TED procedures by stratum (ambiguous 45%, weak 25%,
clear 15%, other 15%); round 2 drew where the round-1 model was uncertain
(45%), contested (25%), confident (20%, a fresh precision check) and low
(10%) (`ml/cover_select.py`). 1,048 cases, 10 + 6 labellers:

| | same | none | unsure |
|---|---|---|---|
| certain | 582 | 105 | |
| likely | 207 | 87 | |
| unsure | | | 67 |

**Labeller accuracy on hidden controls** (value to the euro and the winner's
VAT, all NIFs and VATs removed from the dossier): 64 of 64.

## Training and calibration (`python -m ml.train_cover`)

scikit-learn `HistGradientBoostingClassifier` (the company models'
parameters), exported to `fontem-trees/1` JSON. 3,958 labelled pairs, 729
positive. Folds by buyer (one buyer's procedures resemble each other).
Thresholds from out-of-fold scores of the 2,127 *certain* negatives:
`candidate` above all but 0.1%; `auto` above every certain negative the
shipped rule could assert — one with no other pair of its case above
`candidate` (a negative tied with its case's true pair is proposed, never
asserted, by the rule). Both are 0.97314 (`auto` on raw scores would be
0.99092): at this sample size the 0.1% band is empty, and proposals come
only from the rule's ambiguity guards.

## The rule (`cover/decide.choose`)

Per BASE procedure, its best TED candidate above `candidate`: **assert** when
above `auto`, the procedure's second-best TED is below `candidate`, and no
other BASE procedure claims that TED procedure above `candidate`; otherwise
**propose** for review. Every contract of an asserted procedure gets
COVERED_BY; contracts already covered, and pairs a reviewer declined, are
left alone.

## Metrics (out-of-fold, the shipped rule per labelled case)

| | found | false | false (certain negatives) |
|---|---|---|---|
| **asserted** | **59.7%** (435 / 729) | 3 (all *likely* labels) | **0** |
| asserted or proposed | 60.0% | 5 | 2 |
| rule "value to the euro + same VAT" | 26.2% | 63 | |

AUC 0.989. By stratum (found when asserted): confident 90.9% (0 false; the
fresh precision check), clear 93.3%, other 70.2%, weak 63.8%, contested 48.5%,
ambiguous 45.3%, uncertain 31.5%, low 0% (6 positives in 171 pairs). The
sample is weighted to hard cases; the population figure is below.

**Offline dry run over every candidate pair** (the rule, the shipped model):
28,967 BASE procedures asserted against 28,967 TED procedures — 68.0% of
the TED procedures with candidates, 59% of all 49,200 Portuguese TED
procedures; 1,091 BASE procedures proposed against 972 TED procedures (2.3%).

## Known limits

- TED framework agreements against BASE call-offs under them: labelled
  *different* (a call-off is a later award), but few examples; the highest
  scoring *likely* negative is one (0.9996).
- A TED notice reporting one lot of a large BASE call-off procedure, to the
  cent, is under-found (few such positives).
- The previous year's identical contract (value within 2%, same winner,
  signed 13 months before) is the hardest certain negative; the true one is
  sometimes missing from BASE's window.
- TED buyers with no NIF and no SAME_AS to one (about 6% of TED procedures)
  are not matched in production.
- No retraction path yet for a wrong asserted COVERED_BY (needs a relationship
  retraction event in the schema and both sinks).

## Retrain and release

```sh
cd ../fontem-api && .venv/bin/python ../fontem-consolidator/ml/build_cover_base.py \
    <contratos dir> base_payloads.jsonl.gz
NEO4J_URI=... python -m ml.dump_cover_ted ted_pt.jsonl            # fontem-prod, read-only
python -m ml.build_cover_pairs base_payloads.jsonl.gz ted_pt.jsonl work
python -m ml.cover_dossiers work ted_pt.jsonl r1 600 10 11        # -> labellers
python -m ml.cover_select work/pairs.jsonl.gz <r1 model> picks.jsonl 384 21 --exclude r1/cases.jsonl
python -m ml.cover_dossiers work ted_pt.jsonl r2 384 6 22 --exclude r1/cases.jsonl --pick picks.jsonl
python -m ml.train_cover src/consolidator/ml/models/contract_cover_v1.json \
    tests/unit/fixtures/contract_cover_v1_golden.json report.json \
    --pairs work/pairs.jsonl.gz --cases r1/cases.jsonl r2/cases.jsonl \
    --labels r1/labels_*.jsonl r2/labels_*.jsonl
```

# contract-cover-fr — model card (v1, 2026-12-12)

Which DECP (France) procedures are the same procurement as a TED procedure:
contract-cover's counterpart for `source: 'decp-fr'` (fontem-api
`load_decp_fr`; gitops `docs/roadmap/decp-fr-ingest.md`). Same code
(`src/consolidator/cover/`, one `Register` per source), its own model and rule.
Job: `python -m src.consolidator.cover --register decp-fr [--write]`.

## What is different in France

- **No procedure id.** The loader groups the lots a buyer notified together
  under one title, so the lots of one TED procedure can be several groups.
  Several groups may claim one TED procedure (`Register.splits`): they are
  asserted together when every two of them are lots of one award (notified
  within 60 days, to different winners or under different titles), and go to
  review otherwise.
- **A buyer is a SIREN.** TED holds a third of the large ones under their
  platform's own number; fontem-api's `decp_fr_buyers` joins 1,290 of them
  (65,471 TED contracts) by the contracts published in both.
- **The titles agree word for word** more often than not: the same platforms
  publish both. The winner is in the TED notice by name only.

## Features (60: contract-cover's 49 + 11)

Word-for-word title and title root; the same lot number or another one; another
year; the register names no winner; how much better this title fits than the
next candidate's, on either side; how many days nearer than a twin under the
same title (a contract let again every year); one value with VAT and one
without. Measured and not kept: "another candidate already explains the whole
notice" (no gain).

## Data (`ml/releases/contract-cover-fr-v1.json`, MinIO `s3://ml-datasets/contract-cover-fr/v1/`)

DECP: 1,594,365 contracts through the loader's own functions
(`ml/build_cover_decp.py`). TED: 289,473 current contracts of French buyers since
2018-06, fontem-prod read-only. Candidates: 1,530,204 pairs; 189,476 TED
procedures have one.

Labels (`ml/cover_labelling_brief_fr.md`): 700 cases and 44 hidden controls, 11
labellers. Round 1 by stratum (ambiguous 45%, weak 25%, clear 15%, other 15%);
round 2 where the round-1 model was uncertain, contested, confident or low.
780 positive pairs, 25 cases unsure. Controls: 43 of 44 right. Three verdicts
adjudicated after reading every disagreement the model was confident about: the
labeller had named the record carrying the total and called its lots different.

## Choosing the model and the bar (out of fold, folds by buyer)

| model, on the 384 cases of round 1 | asserted | false (certain) |
|---|---|---|
| Portugal's, as shipped | 40.0% | 0 (0) |
| Portugal's, thresholds from French labels | 61.1% | 0 (0) |
| trained on France, 49 features | 73.4% | 9 (0) |
| trained on France and Portugal, 49 features | 75.7% | 8 (0) |
| **trained on France, 60 features** | **80.6%** | 7 (0) |

On both rounds pooling Portugal's labels in made no difference beyond noise, so
the shipped model is trained on France alone.

**The bar is 0.90**, not the highest scoring negative. Round 2 was drawn to be
hard; its top negatives are labelling slips as often as lookalikes, and one of
them would have set the bar at 0.998. Round 2's strata weighted back to the
whole population (a *likely* "different" counted as an error):

| bar | pairs asserted | precision | recall | TED procedures covered |
|---|---|---|---|---|
| 0.80 | 174,156 | 96.5% | 88.6% | 134,361 |
| **0.90** | **166,974** | **97.3%** | **85.7%** | **131,857** |
| 0.95 | 161,310 | 97.2% | 82.7% | 129,227 |
| 0.98 | 154,356 | 97.3% | 79.2% | 127,077 |
| 0.99 | 142,099 | 98.2% | 73.6% | 121,393 |

From 0.90 to 0.98 precision does not move: a higher bar only drops right
answers. A missed pair counts a contract twice; a wrong one leaves a contract
out of the totals.

## Result over the whole register (offline, the shipped rule)

175,658 DECP procedures (315,281 contracts) asserted against **131,190 TED
procedures**: 69% of those with a candidate, 45% of all French TED contracts
since mid-2018. 6,343 procedures proposed for review (2,816 TED procedures with
nothing asserted).

**Blind audit** of 200 random TED procedures asserted: 265 assertions, **1
wrong, 7 that the record cannot settle**.

## Known limits

- What remains wrong is mostly the same firm, buyer and week for something
  else, where the titles are only a lot's name ("LOT 7 TOITURE TERRASSE").
- A notice for a framework against an order under it, when DECP does not mark
  the order ("marché subséquent").
- A contract two feeds publish under different dates or amounts can still be
  two records (`decp_fr_identity`); both are then covered.
- TED winners carry no company number in the graph, though French eForms
  notices often publish their SIRET: the loader keeps VAT numbers only. With
  it the winner feature would be a fact instead of a name match.

## Retrain and release

```sh
cd ../fontem-api && .venv/bin/python ../fontem-consolidator/ml/build_cover_decp.py \
    decp.parquet cover-decp-fr-v1.jsonl.gz
NEO4J_URI=... python -m ml.dump_cover_ted ted_fr.jsonl FRA 2018-06      # read-only
python -m ml.build_cover_pairs cover-decp-fr-v1.jsonl.gz ted_fr.jsonl work \
    --register decp-fr --buyers ted_buyers_fr.json [--part 0/3 ...]
python -m ml.cover_dossiers work ted_fr.jsonl r1 360 6 101 --register decp-fr   # -> labellers
python -m ml.cover_select work/pairs.jsonl.gz r1_model.json picks.jsonl 340 202 --exclude r1/cases.jsonl
python -m ml.cover_dossiers work ted_fr.jsonl r2 340 5 203 --register decp-fr \
    --exclude r1/cases.jsonl --pick picks.jsonl
python -m ml.train_cover src/consolidator/ml/models/contract_cover_fr_v1.json \
    tests/unit/fixtures/contract_cover_fr_v1_golden.json report.json \
    --pairs work/pairs.jsonl.gz --cases r1/cases.jsonl r2/cases.jsonl \
    --labels r1/labels_*.jsonl r2/labels_*.jsonl r2/adjudicated.jsonl \
    --register decp-fr --base work/base_by_buyer.tsv.gz \
    --population contested=26951 confident=104698 low=43661 uncertain=14166 --threshold 0.9
```

# Shareholder model (`shareholder_match_v1.json`, src/consolidator/holders)

Links each company an owners' table of a French listed company's annual report names (a record
fontem-api's `holders` step mints, keyed by issuer and name, with an `owns` edge to the issuer)
to the company in the graph it is. Persons and families never reach the graph (owner,
2026-12-25), so the lane only ever sees companies. Release `ml/releases/shareholder-match-v1.json`
(MinIO `s3://ml-datasets/shareholder-match/v1/`).

- **Pool** (`holders/graph.py`), loose on purpose: around the issuer across its SAME_AS twins
  (owners, corporate directors, parents; two hops; their twins) and by name (full text,
  `search_company` 15, `search_fund` 5). Never: the issuer, its subsidiaries, other records.
  2,280 records, median 34 candidates.
- **Shortlist and features** (`holders/features.py`): the six best by a cheap order (name
  likeness, a tie bonus); 45 features of names, competition, tie, the candidate, forms,
  countries, dates and the record.
- **Labels** (`ml/holder_labelling_brief.md`, `ml/holder_dossiers.py`): 1,338 cases in four
  rounds. r1 and r2 at random (400 each), r3 every unlabelled record the r2 model asserted
  (516), r4 the 22 left for the final model. A second labeller on 60 cases a round: 158 of
  164 decided cases agree. Two adjudicated corrections (`ml/holder_label_corrections.json`).
  Records under an issuer whose company link was known wrong on 2026-12-25 are left out
  (`ml/holder_wrong_issuers_2026-12-25.json`): their pools are not the ones the job sees.
- **Decision** (`holders/decide.py`): only candidates tied to the issuer are asserted, behind
  vetoes and record-level rules; the rest above `candidate` is proposed.
- **Thresholds** (`python -m ml.train_holders`): `auto` is the lowest score at which the rule
  asserts no labelled-wrong link out of fold, a *likely* "different" counted as wrong.

Measured (2026-12-26):

| | records | links asserted | wrong |
|---|---:|---:|---:|
| r1 model on r2 (held out, random) | 364 | 131 | 0 |
| r2 model on r3 (held out, every assertion) | 502 | 492 | 0 |
| final model, out of fold by issuer | 1,239 | 692 | 0 |
| final model over the population | 2,249 | 714 | (all hand-checked) |
| shadow run on prod's records (2026-12-26) | 2,268 | 702 | 0 (692 by label, 10 by hand) |

Zero wrong in 692 bounds the share of false links below 0.43% (95%); the 702 links the
lane asserts on prod's records were each checked, by a label or by hand. The shadow run
added two rules: a holder named as its issuer is never asserted (VISIODENT's table, filed
under its holding), and a lookalike counts from odds of 0.3 (a bare "Amundi" beside
Amundi SA and Amundi Group). One link is a judgement: "Bpifrance Investissements
(Innobio)" to Bpifrance Investissement, the management company that holds the fund's
shares (an FCPR has no legal personality). New records (next year's
reports) are where the residual risk is. Recall: 55% of the records that have a company in
the graph get it asserted; 837 more links are proposed for review, 92% of them right on r2.

Retrain: dump the pools from the graph (`python -m src.consolidator.holders --dump pool.jsonl`),
label new cases (`ml.holder_dossiers`), `ml.train_holders` with every round, check with
`ml.eval_holders` on a round the model was not trained on, `ml.publish --name shareholder-match`.
