"""Learned company matching: gradient-boosted trees over names and contracts.

Retrieval is the fuzzy rule's: the Company.name fulltext index, same
country, top settings.ml_match_top_k. Each hit is then scored by the
company-match model (src/consolidator/ml/) on its name and on what the two
companies' contracts share -- buyers, places, sectors, years, prices.

Decisions, from thresholds calibrated on held-out negatives (ml/train.py):
- above the regime's `auto` threshold, no calibration negative scored this
  high (FP0): assert, through the global auto-merge gate like any rule
  that is not a hard-identifier match;
- above `candidate` (0.1% of negatives above it): a :SAME_AS_CANDIDATE;
- below: nothing.
The regime is "context" when both companies have contracts and "name_only"
otherwise; a GLEIF record has no contracts, so it meets a TED supplier on
names alone and against a stricter bar.

Out of the model's domain, it abstains:
- names that fold to the same string are the same-name problem, which this
  model was not trained or calibrated for (exact_name_country_match flags
  them, as before);
- pairs below the token-set ratio the training negatives were drawn at:
  the model never saw a dissimilar name next to a shared buyer list, and a
  hospital's two unrelated suppliers must not look like one firm to it;
- hard-identifier conflicts (different LEI / VAT / CIK / registration
  number) are different companies whatever the score.

Off unless settings.ml_match_enabled: prod renders this chart from main.

With settings.ml_encoder_url, the pair encoder (src/encoder/) is asked about
the same candidates, in one request an entity, and what it would do under
the same holds and vetoes goes into the decision's details. Then:
- settings.ml_encoder_decides off (shadow): the trees decide; where either
  model acts, both opinions are recorded (audit.record_shadow);
- on (owner, 2026-12-22): either model decides. The pair is asserted if
  either is past its automatic line and proposed if either is past its
  candidate line; the vetoes and holds bind both. Without an answer from
  the encoder, the trees decide alone.
"""

import math
import re

from src.config import settings
from src.consolidator import audit
from src.consolidator.joint_bids import looks_like_consortium
from src.consolidator.ml import encoder as ml_encoder
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.cluster import cluster_conflict, load_cluster_profiles
from src.consolidator.ml.context import load_wide_profiles
from src.consolidator.ml.features import (FEATURES_V4, in_domain_v2, pair_features,
                                          pair_features_v2, pair_features_v4, same_name,
                                          token_set)
from src.consolidator.ml.pair_text import pair_text
from src.consolidator.ml.profile import Profile, load_profiles
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule
from src.consolidator.rules.company.fuzzy import _lucene_sanitize, _numbers_agree
from src.consolidator.rules.company.legal_forms import name_words
from src.consolidator.rules.conflict import find_conflict


V2_PATH = ml_model.DEFAULT_PATH.with_name("company_match_v2.json")
V4_PATH = ml_model.DEFAULT_PATH.with_name("company_match_v4.json")
# A cluster is searched under this many of its spellings, its own first.
SEARCH_SPELLINGS = 3


def _model() -> ml_model.TreeModel:
    if settings.ml_match_pooling and settings.ml_match_wide:
        return ml_model.cached(settings.ml_match_v4_model_path or str(V4_PATH))
    if settings.ml_match_pooling:
        return ml_model.cached(settings.ml_match_v2_model_path or str(V2_PATH))
    return ml_model.cached(settings.ml_match_model_path or str(ml_model.DEFAULT_PATH))


def _regime(mine: Profile, theirs: Profile, split_pooled: bool) -> str:
    regime = "context" if mine.has_context and theirs.has_context else "name_only"
    if split_pooled and (mine.members > 1 or theirs.members > 1):
        regime += "_pooled"
    return regime


def _featurize(model: ml_model.TreeModel, closest: bool):
    """The pair-feature function the model was trained on. v4 may keep a
    selection of FEATURES_V4: the full vector is computed and the model's own
    columns picked by name."""
    if model.version == "4":
        cols = [FEATURES_V4.index(f) for f in model.features]
        return lambda a, b: _pick(pair_features_v4(a, b), cols)
    return lambda a, b: pair_features_v2(a, b, closest)


def two_companies_by_name(a: dict, b: dict) -> str | None:
    """Why two names, however alike, may be two legal persons; None when
    nothing in them says so. Such a pair is proposed, never asserted.

    - "legal_forms_differ": both state a form and not the same one. "Proplasma
      Sp. z o.o." runs "Proplasma Sp. z o.o. Sp. K.".
    - "joint_bid": a side names a consortium, which is none of its members and
      may list others the next time.
    - "numbers_differ": both names carry numbers, and not the same ones:
      sister companies ("Juvex III" / "Juvex IV"), schools, hospitals, lots.
      The lines of the 2026-12-21 retraining were drawn by such pairs.
    """
    forms = [name_words(n.get("name") or "", a.get("country"))[1] for n in (a, b)]
    if forms[0] and forms[1] and forms[0] != forms[1]:
        return "legal_forms_differ"
    if looks_like_consortium(a) or looks_like_consortium(b):
        return "joint_bid"
    names = [n.get("name") or "" for n in (a, b)]
    numerals = [_roman(n) for n in names]
    if not _numbers_agree(*names) or all(numerals) and numerals[0] != numerals[1]:
        return "numbers_differ"
    return None


#: II to XXIX written out: sister companies number themselves so ("Juvex IV",
#: "Meeting Point V"). A lone I is a word in too many languages to count.
#: Not in fuzzy._numbers: the model's features read that.
_ONES = ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")
_ROMAN = frozenset(tens + ones for tens in ("", "X", "XX") for ones in _ONES) - {"", "I"}
_LETTERS = re.compile(r"[IVX]+")


def _roman(name: str) -> frozenset[str]:
    """Numerals standing alone: not inside a word, an abbreviation ("I.M.")
    or a compound ("X-Ray"). A plain scan, so no name can make it backtrack."""
    found = set()
    for m in _LETTERS.finditer(name):
        before = name[m.start() - 1] if m.start() else " "
        after = name[m.end()] if m.end() < len(name) else " "
        if m.group() in _ROMAN and not (before.isalnum() or before in "._") \
                and not (after.isalnum() or after in "._-"):
            found.add(m.group())
    return frozenset(found)


def _pick(values: list[float], cols: list[int]) -> list[float]:
    return [values[i] for i in cols]


def _variant(model: ml_model.TreeModel) -> tuple[bool, bool]:
    """(closest, split) as the model was trained: names judged on the closest
    spellings of two clusters or on each node's own; pooled pairs calibrated
    apart or with single ones. Read from the model file, so the rule and the
    weights cannot disagree."""
    training = model.meta.get("training", {})
    closest = training.get("spelling", "closest") == "closest"
    return closest, training.get("calibration", "split") == "split"


class MlCompanyMatch(Rule):
    name = "ml_company_match"
    description = (
        "Company-match model (gradient-boosted trees on names, legal forms and "
        "shared buyers / places / sectors of the two companies' contracts). "
        "Asserts above its FP0 threshold, flags above FP0.1; abstains on "
        "identical names and dissimilar ones."
    )
    entity_types = {"Company"}
    # After the hard-identifier rules (1.0) and GLEIF succession (0.98),
    # before the name rules (0.95): an assertion here spares them the pair.
    confidence = 0.96
    action = "flag"

    async def applies(self, entity: Entity) -> bool:
        if not settings.ml_match_enabled:
            return False
        _model()  # a missing or unreadable model fails here, where the engine logs and skips
        return bool(entity.properties.get("name")) and bool(entity.properties.get("country"))

    async def _search(self, entity: Entity, name: str | None = None) -> list[dict]:
        # Imported lazily so unit tests patching the module-level
        # `get_driver` see the patched callable.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        # Lower case: Lucene reads upper-case AND / OR / NOT as operators.
        text = _lucene_sanitize(name or entity.properties["name"]).lower()
        if not text:
            return []
        driver = await get_driver()
        async with driver.session() as session:
            result = await session.run(
                """
                CALL db.index.fulltext.queryNodes('company_name_ft', $text)
                YIELD node
                WHERE node.gmr_id <> $self_id AND node.country = $country
                RETURN node
                LIMIT $limit
                """,
                text=text, self_id=entity.id, country=entity.properties["country"],
                limit=settings.ml_match_top_k,
            )
            return [dict(record["node"]) async for record in result]

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        if settings.ml_match_pooling:
            return await self._pooled_candidates(entity)
        model = _model()
        name = entity.properties["name"]
        hits = [
            props for props in await self._search(entity)
            if props.get("name") and not same_name(name, props["name"])
            and token_set(name, props["name"]) >= model.min_token_set
        ]
        if not hits:
            return []
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        profiles = await load_profiles(
            await get_driver(), None, [entity.id] + [h["gmr_id"] for h in hits],
            max_contracts=settings.ml_match_max_contracts,
        )
        mine = profiles.get(entity.id) or Profile(name=name, country=entity.properties["country"])
        out = []
        for props in hits:
            theirs = profiles.get(props["gmr_id"])
            if theirs is None:
                continue
            regime = "context" if mine.has_context and theirs.has_context else "name_only"
            out.append(Candidate(
                entity=Entity("Company", props["gmr_id"], props),
                context={"ml_probability": model.probability(pair_features(mine, theirs)),
                         "ml_regime": regime},
            ))
        return out

    async def _pooled_candidates(self, entity: Entity) -> list[Candidate]:
        """v2: each side read as its SAME_AS cluster (ml/cluster.py); members of
        it are never candidates; identifiers are checked across both clusters."""
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        model = _model()
        driver = await get_driver()
        loader = load_wide_profiles if model.version == "4" else load_cluster_profiles
        mine = (await loader(driver, None, [entity.id],
                             max_contracts=settings.ml_match_max_contracts)
                ).get(entity.id) or Profile(name=entity.properties["name"],
                                            country=entity.properties["country"])
        hits = await self._cluster_hits(entity, mine, model)
        if not hits:
            return []
        theirs_by_id = await loader(driver, None, list(hits),
                                    max_contracts=settings.ml_match_max_contracts)
        scored = (self._score_pooled(entity, mine, hit, theirs_by_id.get(hit[0]), model)
                  for hit in hits.items())
        candidates = [c for c in scored if c is not None]
        # A vetoed pair stays unmatched whatever the encoder says (in shared,
        # more than half the candidates): it is not asked about them.
        await ask_encoder(mine, theirs_by_id, [c for c in candidates if not vetoed(entity, c)])
        return candidates

    async def _cluster_hits(self, entity: Entity, mine: Profile, model) -> dict[str, dict]:
        """Fulltext hits for the cluster, in the model's domain, not members of it.
        A cluster judged on its own spelling is searched under it alone."""
        closest, _ = _variant(model)
        hits: dict[str, dict] = {}
        for spelling in mine.spellings[:SEARCH_SPELLINGS if closest else 1]:
            for props in await self._search(entity, spelling):
                gid = props.get("gmr_id")
                if not gid or not props.get("name") or gid in mine.member_ids or gid in hits:
                    continue
                if in_domain_v2(mine, Profile(props["name"]), model.min_token_set, closest):
                    hits[gid] = props
        return hits

    @staticmethod
    def _score_pooled(entity: Entity, mine: Profile, hit: tuple[str, dict],
                      theirs: Profile | None, model) -> Candidate | None:
        gid, props = hit
        closest, split = _variant(model)
        if theirs is None or entity.id in theirs.member_ids \
                or not in_domain_v2(mine, theirs, model.min_token_set, closest):
            return None
        conflict = cluster_conflict(mine, theirs)
        return Candidate(
            entity=Entity("Company", gid, props),
            context={"ml_probability": model.probability(_featurize(model, closest)(mine, theirs)),
                     "ml_regime": _regime(mine, theirs, split),
                     "ml_cluster_sizes": [mine.members, theirs.members],
                     "ml_cluster_conflict": conflict[0] if conflict else None},
        )

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        model = _model()
        p = float(candidate.context["ml_probability"])
        regime = candidate.context["ml_regime"]
        th = model.thresholds[regime]
        details = {"ml_probability": p, "ml_regime": regime,
                   "ml_model": f"{model.name}/{model.version}"}
        if candidate.context.get("ml_cluster_sizes"):
            details["ml_cluster_sizes"] = candidate.context["ml_cluster_sizes"]
        action = "noop"
        if find_conflict(entity, candidate) is not None:
            details["skipped"] = "hard_id_conflict"
        elif candidate.context.get("ml_cluster_conflict"):
            # Different identifiers somewhere in the two clusters: SAME_AS is
            # transitive, so asserting this pair would join two companies.
            details["skipped"] = "cluster_id_conflict"
            details["conflicting_property"] = candidate.context["ml_cluster_conflict"]
        elif p > th.auto:
            doubt = two_companies_by_name(entity.properties, candidate.entity.properties)
            action = "flag" if doubt else "merge"
            details["ml_threshold"] = th.auto
            if doubt:
                details["held_for_review"] = doubt
        elif p > th.candidate:
            action = "flag"
            details["ml_threshold"] = th.candidate
        confidence = p
        if candidate.context.get("encoder"):
            action, confidence = await _with_encoder(entity, candidate, action, details)
        return Decision(
            rule_name=self.name, action=action, source_id=entity.id,
            target_id=candidate.entity.id, confidence=confidence if action != "noop" else 0.0,
            entity_type="Company", details=details,
        )


#: Strength of an action, for "either model decides".
_STRENGTH = {"noop": 0, "flag": 1, "merge": 2}


def vetoed(entity: Entity, candidate: Candidate) -> bool:
    """Identifiers that differ between the two nodes or the two clusters: the
    rule matches such a pair under no score (resolve's "skipped")."""
    return bool(candidate.context.get("ml_cluster_conflict")) \
        or find_conflict(entity, candidate) is not None


async def ask_encoder(mine: Profile, theirs_by_id: dict[str, Profile],
                      candidates: list[Candidate]) -> None:
    """The encoder's score, regime and lines on each candidate's context;
    nothing when no encoder is configured or it has no opinion."""
    encoder = ml_encoder.client()
    if encoder is None or not candidates:
        return
    sides = [theirs_by_id[c.entity.id] for c in candidates]
    opinion = await encoder.opinion([pair_text(mine, theirs) for theirs in sides])
    if opinion is None:
        return
    for candidate, theirs, score in zip(candidates, sides, opinion.scores):
        regime = "context" if mine.has_context and theirs.has_context else "name_only"
        if regime in opinion.lines:
            candidate.context["encoder"] = {"model": opinion.model, "score": score,
                                            "regime": regime, "lines": opinion.lines[regime]}


def encoder_would(entity: Entity, candidate: Candidate,
                  skipped: str | None) -> tuple[str, str | None]:
    """(action, hold) the encoder's score calls for, under the rule's own
    vetoes and holds: a conflict stops it, two companies by name are proposed."""
    shadow = candidate.context["encoder"]
    if skipped:
        return "noop", None
    if shadow["score"] > shadow["lines"]["auto"]:
        doubt = two_companies_by_name(entity.properties, candidate.entity.properties)
        return ("flag" if doubt else "merge"), doubt
    if shadow["score"] > shadow["lines"]["candidate"]:
        return "flag", None
    return "noop", None


async def _with_encoder(entity: Entity, candidate: Candidate, action: str,
                        details: dict) -> tuple[str, float]:
    """(action, confidence) once the encoder's opinion is in: the trees' own in
    shadow, the stronger of the two when the encoder decides too."""
    shadow = candidate.context["encoder"]
    would, doubt = encoder_would(entity, candidate, details.get("skipped"))
    details.update(encoder_model=shadow["model"], encoder_score=round(shadow["score"], 4),
                   encoder_would=would)
    confidence = details["ml_probability"]
    if settings.ml_encoder_decides:
        strongest = max(_STRENGTH[action], _STRENGTH[would])
        details["decided_by"] = [name for name, act in (("trees", action), ("encoder", would))
                                 if act != "noop" and _STRENGTH[act] == strongest]
        if _STRENGTH[would] > _STRENGTH[action]:
            line = "auto" if would == "merge" else "candidate"
            details["encoder_threshold"] = shadow["lines"][line]
            if doubt:
                details["held_for_review"] = doubt
            # The encoder's logit as a probability: it decided, so it speaks for the pair.
            return would, max(confidence, 1 / (1 + math.exp(-shadow["score"])))
        return action, confidence
    if action != "noop" or would != "noop":
        await audit.record_shadow(
            source_id=entity.id, target_id=candidate.entity.id, regime=shadow["regime"],
            tree_probability=details["ml_probability"], tree_action=action,
            encoder_model=shadow["model"], encoder_score=shadow["score"], encoder_action=would,
            held=details.get("held_for_review") or doubt, skipped=details.get("skipped"))
    return action, confidence
