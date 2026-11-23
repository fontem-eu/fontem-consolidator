"""Learned same-name matching: two companies with one name, told apart by the rest.

The company-match model (ml_match.py) abstains when two names fold to one
string; this rule takes exactly those pairs. Retrieval is the exact-name
rule's (Company.name_clean + country, indexed); the same-name model scores
each pair on what the two companies' contracts share and on who ELSE bears
the name (src/consolidator/ml/population.py), excluding the pair.

Decisions, from thresholds calibrated on held-out same-name negatives
(ml/train_same_name.py), per regime (both with contracts, or not):
above `auto` (FP0) assert, through the global auto-merge gate; above
`candidate` (FP0.1) a :SAME_AS_CANDIDATE; below, nothing. A hard-identifier
conflict is a different company whatever the score.

Off unless settings.ml_same_name_enabled: prod renders this chart from main.
"""

from src.config import settings
from src.consolidator.ml import model as ml_model
from src.consolidator.ml.features import pair_features, same_name
from src.consolidator.ml.population import load_population
from src.consolidator.ml.profile import Profile, load_profiles
from src.consolidator.rules.base import Candidate, Decision, Entity, Rule
from src.consolidator.rules.conflict import find_conflict

DEFAULT_PATH = ml_model.DEFAULT_PATH.with_name("company_same_name_v1.json")
# More namesakes than this and the name says nothing on its own; the
# population read caps at 500 as well.
MAX_CANDIDATES = 50


def _model() -> ml_model.TreeModel:
    return ml_model.cached(settings.ml_same_name_model_path or str(DEFAULT_PATH))


class MlSameNameMatch(Rule):
    name = "ml_same_name_match"
    description = (
        "Same-name model (gradient-boosted trees on what two same-named companies' "
        "contracts share and on who else bears the name). Asserts above its FP0 "
        "threshold, flags above FP0.1; only for names that fold to one string."
    )
    entity_types = {"Company"}
    # Beside ml_company_match: after the identifier rules, before the name rules.
    confidence = 0.96
    action = "flag"

    async def applies(self, entity: Entity) -> bool:
        if not settings.ml_same_name_enabled:
            return False
        _model()  # a missing or unreadable model fails here, where the engine logs and skips
        return bool(entity.properties.get("name")) and bool(entity.properties.get("country"))

    async def _namesakes(self, driver, entity: Entity) -> list[dict]:
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (c:Company)
                USING INDEX c:Company(name_clean)
                WHERE c.name_clean = coalesce($clean, apoc.text.clean($name))
                  AND c.country = $country AND c.gmr_id <> $self_id
                RETURN c
                LIMIT $limit
                """,
                clean=entity.properties.get("name_clean"), name=entity.properties["name"],
                country=entity.properties["country"], self_id=entity.id, limit=MAX_CANDIDATES,
            )
            return [dict(record["c"]) async for record in result]

    async def find_candidates(self, entity: Entity) -> list[Candidate]:
        from src.consolidator.neo4j.client import get_driver  # pylint: disable=import-outside-toplevel
        driver = await get_driver()
        hits = [p for p in await self._namesakes(driver, entity)
                if p.get("name") and same_name(entity.properties["name"], p["name"])]
        if not hits:
            return []
        profiles, population = await self._read(driver, entity, hits)
        return self._score(entity, hits, profiles, population)

    @staticmethod
    async def _read(driver, entity: Entity, hits: list[dict]):
        """Both companies' contracts and who else bears the name, pair excluded."""
        profiles = await load_profiles(driver, None, [entity.id] + [h["gmr_id"] for h in hits],
                                       max_contracts=settings.ml_match_max_contracts)
        population = await load_population(driver, None, [
            {"key": h["gmr_id"], "clean": entity.properties.get("name_clean"),
             "name": entity.properties["name"], "country": entity.properties["country"],
             "exclude": [entity.id, h["gmr_id"]]} for h in hits])
        return profiles, population

    @staticmethod
    def _score(entity: Entity, hits: list[dict], profiles: dict,
               population: dict) -> list[Candidate]:
        model = _model()
        mine = profiles.get(entity.id) or Profile(name=entity.properties["name"],
                                                  country=entity.properties["country"])
        out = []
        for props in hits:
            theirs = profiles.get(props["gmr_id"])
            if theirs is None or props["gmr_id"] not in population:
                continue
            regime = "context" if mine.has_context and theirs.has_context else "name_only"
            x = pair_features(mine, theirs) + population[props["gmr_id"]]
            out.append(Candidate(
                entity=Entity("Company", props["gmr_id"], props),
                context={"ml_probability": model.probability(x), "ml_regime": regime},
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
