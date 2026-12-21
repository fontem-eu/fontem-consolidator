# company-match experiments (2026-11-23)

Two questions from the owner, on the v1 data (`ml/releases/company-match-v1.json`)
and the same-name data (`data-same-name-v2.json`, MinIO
`s3://ml-datasets/company-match/vsame-name-2/`). Every model number is
out-of-fold (5 folds, grouped by company, or by name for same-name pairs), on
real pairs only; synthetic positives only train.

## 1. Do trees on the rules' own fields reproduce the rules engine? (`rules_vs_model.py`)

`fuzzy_name_same_country` and `exact_name_country_match` are replicated with
their own module functions, including the #417–#425 `review_cap` (assert only
the same name). The fuzzy rule's ambiguity read needs the graph and is taken
as clear, which overstates what it asserts. Identifier rules are not compared:
these labels are identifiers.

**Reproduction.** Trees given only the two names reproduce the fuzzy rule's
decision on 97.8% of 51,745 pairs. Trained on the truth instead, the same name
features reach **85.6% recall at the fuzzy rule's own FPR (2.87%) against its
29.8%**.

**Quality, on BASE** (no identifiers on either side, so no veto helps either):

| | recall | false positives / 17,349 | precision |
|---|---|---|---|
| fuzzy, asserts (≥ 0.97) | 13.9% | 11 (0.063%) | 99.0% |
| model, asserts (FP0) | 14.5% | 0 in-sample; ~1 in 10,000 cross-fold | 100% |
| rules, anything proposed (fuzzy ∪ exact) | 30.1% | 160 (0.92%) | 93.6% |
| model, proposed (FP0.1) | 50.7% | 11 (0.063%) | 99.7% |
| rules ∪ model | 57.4% | 166 | 96.4% |

Across all real pairs, the rules catch 813 positives the model does not —
413 identical names (the model abstains) and 400 the model leaves outside its
token-set gate or scores below its candidate threshold — and propose 5,544
negatives there, most of them LEI conflicts the identifier veto blocks in
production.

## 2. Same country, same name (`same_name.py`)

Same-name data: BASE 2020–2026 (each company's contracts split in two halves;
positives = one NIF's halves, negatives = two NIFs bearing one folded name)
and the shared graph (identical `name_clean` + country, labelled by VAT/LEI).
4,723 real positives, 7,866 negatives.

| variant | context: recall @FP0 / @FP0.1 | name-only: @FP0 / @FP0.1 |
|---|---|---|
| M0 shipped v1, abstention lifted | 3.4% / 5.0% — asserts 33 of 1,374 negatives at its own threshold | 0% / 0% |
| M1 general + same-name rows | 2.8% / 3.4% | 0% / 0.3% |
| M2 M1 + name frequency | 80.4% / 81.1% | 74.6% / 74.6% |
| M3 specialist + name frequency | 77.6% / 79.3% | 74.6% / 74.8% |
| M3b specialist, no name frequency | 13.0% / 18.8% | 0% / 1.7% |

What the name-frequency numbers are made of, on BASE (a complete register —
every supplier has a NIF):

| BASE same-name positives | M3 @FP0 | M3b @FP0 |
|---|---|---|
| the name is borne by one company (3,524) | 100% | 12.7% |
| the name is borne by several (733) | 18.8% (context) / 0.3% (name-only) | 22.8% / 0.1% |

So:

- **"One registered company bears this name" is a rule, not a model.** Where a
  register is complete, two records with a name only one company holds are
  that company. It is the fuzzy rule's ambiguity read in another form, and it
  is only as safe as the register is complete. In the graph the count must be
  of distinct register-issued identifiers, not nodes: the duplicates
  themselves are nodes.
- **When several companies bear the name, contracts settle about a fifth** of
  pairs at FP0 when both sides have contracts, and nothing settles them on names alone.
- **A specialist beats a fair share in the general model.** Adding same-name
  rows to v1 (M1) halves its different-name assert recall (15.6% → 7.4%)
  and does not learn same-name either.
- **The fuzzy rule's same-name path rests on its ambiguity read.** On the 452
  BASE same-name negatives (no identifiers anywhere), its `review_cap` would
  assert 304 (67%) unless the read finds relatives with register numbers.
  Once Portugal's suppliers are loaded, their NIFs must land as
  `registered_as` for that read to see them.

## 3. Are the rules redundant with the ML stack? (verdict)

Decision volume in fontem-shared, last 30 days (recorded outcomes):
fuzzy 9,388 asserts / 89,698 flags; company↔authority twin 8,173 / 642;
exact name+country 1,918 flags; successor 9 flags; exact VAT 1 assert;
GDS similarity 0 (GDS is not loaded in shared, and the sweep excludes it).

| rule | redundant? |
|---|---|
| exact LEI / CIK / VAT | No: they are the ground truth the model is trained and calibrated on |
| successor_lei_match | No: GLEIF succession is information the model does not have |
| company↔authority twin | No: the model matches Company to Company only |
| fuzzy, names that differ | **Yes, dominated**: equal assert recall with fewer false positives; 50.7% vs 26.5% proposed at one-fifteenth the false positives |
| fuzzy, the same name (assert path) | Not yet: v1 abstains; needs the register-count rule + a same-name specialist |
| exact name+country | Not yet: same reason; it is the only recall on same-name pairs today |
| GDS node similarity | Inert in shared; candidate for removal on its own merits |
| authority rules, Wikidata | Out of scope: other entity types / tasks |

## 4. Do SAME_AS clusters make the next match easier? (`cluster_pooling.py`, 2026-11-24)

**Today, no rule reads a cluster.** Every rule scores one node against one node:
`entities.load` reads the node, the model's profile reads that node's own
contracts, `find_conflict` compares the two nodes' own identifiers. Only the
demotion and retraction jobs traverse `:SAME_AS`.

**What clusters hold in prod** (4 gmr_id prefix pages, read-only; 881,380
`:SAME_AS` edges in all): of 6,346 clustered nodes, the median node has 1
contract and its cluster 9; 268 of 983 nodes with no contracts sit in a cluster
that has some. 147 (2.3%) sit in a cluster with two LEIs and 363 (5.7%) with two
valid VATs — typos that pass the check digits (Bayer Hispania ESB08093013 /
ESB08193013) and what look like different firms joined transitively (a 24-node
"ANMAR Spółka z o.o." cluster with two NIPs). A pairwise check cannot see either.

**Pooling, BASE 2024+2025** (2,455 NIFs spelled 3+ ways; two spellings taken as
linked, the third scored; lookalikes of other NIFs retrieved under every spelling
the cluster holds; the shipped model unchanged):

| | same company found | asserted | different company proposed |
|---|---|---|---|
| single node (today) | 40.1% | 8.1% | 3 of 341 |
| pooled cluster | 44.5% | 9.3% | 5 of 581 |

A modest gain on BASE, where every spelling already has contracts; in prod the
larger effect is nodes without contracts gaining their cluster's (name-only →
context regime: 1.4% → 16% at FP0, 25% → 56% at FP0.1). Pool only links that
cleared FP0 or an identifier, and check identifiers across both clusters before
asserting, or one wrong link pulls the next ones with it.

# Would a recurrent network beat the trees? (2026-12-20, `rnn_vs_trees.py`)

The owner asked whether an RNN instead of the gradient-boosted trees would do
better. Four models on company-match v4's rows (`ml/train_v4.load`: 92,197 rows
from `base-pt-v4`, `base-pt-pooled-v4` and `hand-labels-v4`, sha256 checked
against `ml/releases/company-match-v4.json`). Same context masking, same five
folds, same country weights; each model scored out of fold and given the
thresholds it would ship with (reliable negatives only: FP0 to assert, FPR 0.1%
to propose). Found / asserted, real pairs:

| model | outside Portugal | Portugal | AUC |
|---|---|---|---|
| **trees** (the shipped recipe, 62 v4 features) | **21.4% / 3.1%** | **58.2% / 14.1%** | **0.993** |
| MLP on the same 62 features | 10.2% / 0.4% | 39.4% / 4.4% | 0.991 |
| char-level siamese BiGRU, names only | 2.6% / 0.4% | 11.2% / 1.7% | 0.955 |
| hybrid: the BiGRU's name encoding beside the 62 features | 15.2% / 1.6% | 38.1% / 5.5% | 0.990 |

The trees row reproduces the v4 model card to the decimal, so the comparison is
on the shipped footing. Reading it:

- **The input matters more than the model family.** On names alone a recurrent
  network separates little at these thresholds. Two firms often carry near-same
  names, and one firm many spellings; what tells them apart is the contract
  context, which the features already carry.
- **On the same features, the trees win.** Both networks have AUCs close to the
  trees', but the thresholds are set at the extremes (no reliable negative
  above the automatic line), and there the trees separate much better.
  Networks smooth their scores; a handful of confident negatives sets their
  line high.
- **The names do add something to a network** (hybrid against MLP outside
  Portugal: 15.2% against 10.2%), but not enough to reach the trees.

**What this does not settle.** The networks were small and briefly trained: the
hybrid has 132,385 parameters (42,528 of them read the names: 32-dimension
character embeddings, a BiGRU of 64 per direction, mean+max pooling, then an MLP
128-64), Adam 2e-3, 4 passes over the data (6 for the MLP), about five minutes a
fold on two CPU cores. They learnt from scratch on 31,229 pairs, 3,151 of them
from outside Portugal. This says a small network from scratch does not beat the
trees here. It says nothing about a larger or a pretrained one: a multilingual
transformer fine-tuned on both records as text is the fair next test.

The asserted column also hangs on very few pairs: outside Portugal 3.1% is 22 of
705, and the line for every model was set by one mislabelled Portuguese pair
(see "Label corrections" in `ml/README.md`).

**Same-name pairs** were not run. Their two names fold to one string, so a
network reading names has nothing to read; that model is limited by its labels
(identifier noise in the same-name band, see the model card in `ml/README.md`),
not by its learner. Clean labels from register facts are its next step.

Run with torch (CPU) in a scratch environment; torch is not in
`ml/requirements.txt`, since this is an experiment and not a training path.
