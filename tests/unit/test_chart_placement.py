"""Every pod the chart makes goes where the environment's values say.

The cover CronJob (templates/cover-cronjob.yaml) was written without the
nodeSelector and tolerations the three Deployments carry. In fontem-prod,
where those values pin pods to the production nodes and no cluster policy
places them, its pod would have landed on whichever untainted node had
room: the development nodes, already at 84-98% of their memory.

Skipped when helm is unavailable rather than silently passing.
"""

import shutil
import subprocess

import pytest
import yaml

pytestmark = pytest.mark.skipif(
    shutil.which("helm") is None, reason="helm not installed"
)

_NODE_SELECTOR = {"node-role.kubernetes.io/production": ""}
_TOLERATIONS = [{"key": "void42.internal/role", "operator": "Equal",
                 "value": "prod", "effect": "NoSchedule"}]


def _pod_specs(tmp_path) -> dict[str, dict]:
    values = tmp_path / "values.yaml"
    values.write_text(yaml.safe_dump({
        "nodeSelector": _NODE_SELECTOR, "tolerations": _TOLERATIONS,
        "cover": {"enabled": True}, "sweeperReplicas": 1, "triggerReplicas": 1,
    }))
    out = subprocess.run(
        ["helm", "template", "t", "deployment", "-f", str(values)],
        capture_output=True, text=True, check=True, cwd=".",
    ).stdout
    specs = {}
    for doc in yaml.safe_load_all(out):
        if not doc:
            continue
        if doc["kind"] == "Deployment":
            specs[doc["metadata"]["name"]] = doc["spec"]["template"]["spec"]
        elif doc["kind"] == "CronJob":
            specs[doc["metadata"]["name"]] = doc["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    return specs


def test_every_pod_takes_the_nodeselector_and_tolerations(tmp_path):
    specs = _pod_specs(tmp_path)
    assert "consolidator-cover" in specs and len(specs) >= 4, sorted(specs)
    for name, spec in specs.items():
        assert spec.get("nodeSelector") == _NODE_SELECTOR, name
        assert spec.get("tolerations") == _TOLERATIONS, name
