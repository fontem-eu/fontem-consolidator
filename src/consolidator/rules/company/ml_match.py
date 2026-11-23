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
"""

from src.config import settings
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import pair_features, same_name, token_set
from src.consolidator.ml.profile import Profile, load_profiles
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule
from src.consolidator.rules.company.fuzzy import _lucene_sanitize
from src.consolidator.rules.conflict import find_conflict


def _model() -> ml_model.TreeModel:
    return ml_model.cached(settings.ml_match_model_path or str(ml_model.DEFAULT_PATH))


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

    async def _search(self, entity: Entity) -> list[dict]:
        # Imported lazily so unit tests patching the module-level
        # `get_driver` see the patched callable.
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        # Lower case: Lucene reads upper-case AND / OR / NOT as operators.
        text = _lucene_sanitize(entity.properties["name"]).lower()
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

    async def resolve(self, entity: Entity, candidate: Candidate) -> Decision:
        model = _model()
        p = float(candidate.context["ml_probability"])
        regime = candidate.context["ml_regime"]
        th = model.thresholds[regime]
        details = {"ml_probability": p, "ml_regime": regime,
                   "ml_model": f"{model.name}/{model.version}"}
        action = "noop"
        if find_conflict(entity, candidate) is not None:
            details["skipped"] = "hard_id_conflict"
        elif p > th.auto:
            action = "merge"
            details["ml_threshold"] = th.auto
        elif p > th.candidate:
            action = "flag"
            details["ml_threshold"] = th.candidate
        return Decision(
            rule_name=self.name, action=action, source_id=entity.id,
            target_id=candidate.entity.id, confidence=p if action != "noop" else 0.0,
            entity_type="Company", details=details,
        )
