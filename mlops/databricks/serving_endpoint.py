"""Create or update a Databricks Model Serving endpoint for a UC model's champion (optionally with a
challenger traffic split), with inference tables on so requests/responses land in Delta for monitoring.

    pip install databricks-sdk mlflow
    DATABRICKS_HOST=... DATABRICKS_TOKEN=... python -m mlops.databricks.serving_endpoint --task ip90 [--challenger-pct 10]

UNTESTED in a workspace. Assumes the model was registered with MLOPS_TARGET=databricks (UC three-level name).
Endpoint aliases are resolved to versions at deploy time: re-run this after every promotion (the Workflow
does this as its last task).
"""
from __future__ import annotations

import argparse

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (AutoCaptureConfigInput, EndpointCoreConfigInput, Route,
                                            ServedEntityInput, TrafficConfig)
from mlflow.tracking import MlflowClient

from mlops import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="ip90", choices=sorted(config.TASKS))
    ap.add_argument("--challenger-pct", type=int, default=0, help="A/B traffic to the challenger (0 = champion only)")
    ap.add_argument("--workload-size", default="Small")
    a = ap.parse_args()

    mlflow.set_registry_uri("databricks-uc")
    task = config.get_task(a.task)
    name = f"{config.UC_CATALOG}.{config.UC_SCHEMA}.{task.model_name}"
    client = MlflowClient()
    champ = client.get_model_version_by_alias(name, config.CHAMPION).version
    entities = [ServedEntityInput(name="champion", entity_name=name, entity_version=str(champ),
                                  workload_size=a.workload_size, scale_to_zero_enabled=True)]
    routes = [Route(served_model_name="champion", traffic_percentage=100 - a.challenger_pct)]
    if a.challenger_pct:
        chall = client.get_model_version_by_alias(name, config.CHALLENGER).version
        entities.append(ServedEntityInput(name="challenger", entity_name=name, entity_version=str(chall),
                                          workload_size=a.workload_size, scale_to_zero_enabled=True))
        routes.append(Route(served_model_name="challenger", traffic_percentage=a.challenger_pct))

    endpoint = task.model_name.replace("_", "-")
    cfg = EndpointCoreConfigInput(
        name=endpoint, served_entities=entities, traffic_config=TrafficConfig(routes=routes),
        auto_capture_config=AutoCaptureConfigInput(catalog_name=config.UC_CATALOG, schema_name=config.UC_SCHEMA,
                                                   table_name_prefix=f"{task.model_name}_inference"))
    w = WorkspaceClient()
    existing = {e.name for e in w.serving_endpoints.list()}
    if endpoint in existing:
        w.serving_endpoints.update_config(name=endpoint, served_entities=entities,
                                          traffic_config=TrafficConfig(routes=routes))
    else:
        w.serving_endpoints.create(name=endpoint, config=cfg)
    print(f"endpoint {endpoint}: champion v{champ}" + (f", challenger {a.challenger_pct}%" if a.challenger_pct else ""))


if __name__ == "__main__":
    main()
