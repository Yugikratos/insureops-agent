"""Create a read-only service principal for an agent. Safe to rerun.

Each agent has its own identity with only what it needs:
- analyst: SELECT on the gold schema and the glossary, and use of the SQL warehouse.
- dataops: EXECUTE on the triage functions, and nothing else. It cannot read any table directly.

The OAuth secret is written to a local Databricks CLI profile in ~/.databrickscfg and is never
printed. No ID or secret is stored in the repository.

Run as a workspace admin from the repository root:
    .venv\\Scripts\\python.exe scripts\\setup_readonly_principal.py --identity dataops
"""

from __future__ import annotations

import argparse
import configparser
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

# The service principal and its local CLI profile share a name.
IDENTITIES = {"analyst": "insureops-readonly", "dataops": "insureops-dataops"}


def grant_statements(application_id: str, gold: str, glossary: str) -> list[str]:
    catalog = gold.split(".")[0]
    ops = glossary.rsplit(".", 1)[0]
    who = f"`{application_id}`"
    return [
        f"GRANT USE CATALOG ON CATALOG {catalog} TO {who}",
        f"GRANT USE SCHEMA ON SCHEMA {gold} TO {who}",
        f"GRANT SELECT ON SCHEMA {gold} TO {who}",
        f"GRANT USE SCHEMA ON SCHEMA {ops} TO {who}",
        f"GRANT SELECT ON TABLE {glossary} TO {who}",
    ]


def dataops_statements(application_id: str, tools: str) -> list[str]:
    who = f"`{application_id}`"
    return [
        f"GRANT USE CATALOG ON CATALOG {tools.split('.')[0]} TO {who}",
        f"GRANT USE SCHEMA ON SCHEMA {tools} TO {who}",
        f"GRANT EXECUTE ON SCHEMA {tools} TO {who}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admin-profile", default=os.environ.get("DATABRICKS_CONFIG_PROFILE"))
    parser.add_argument("--identity", choices=IDENTITIES, default="analyst")
    args = parser.parse_args()
    name = IDENTITIES[args.identity]

    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.iam import Patch, PatchOp, PatchSchema
    from databricks.sdk.service.sql import WarehouseAccessControlRequest, WarehousePermissionLevel

    from agent.settings import analyst_settings, dataops_settings

    settings = analyst_settings()
    w = WorkspaceClient(profile=args.admin_profile)
    found = list(w.service_principals.list(filter=f'displayName eq "{name}"'))
    principal = found[0] if found else w.service_principals.create(display_name=name)
    print(f"Service principal: {name} ({'existing' if found else 'created'})")

    # SQL access only: no workspace access, cluster creation or other entitlements.
    w.service_principals.patch(
        principal.id,
        operations=[
            Patch(
                op=PatchOp.ADD,
                path="entitlements",
                value=[{"value": "databricks-sql-access"}],
            )
        ],
        schemas=[PatchSchema.URN_IETF_PARAMS_SCIM_API_MESSAGES_2_0_PATCH_OP],
    )
    print("Entitlement: databricks-sql-access")

    warehouse = next(x for x in w.warehouses.list() if x.name == settings.sql_warehouse)
    if args.identity == "analyst":
        w.warehouses.update_permissions(
            warehouse.id,
            access_control_list=[
                WarehouseAccessControlRequest(
                    service_principal_name=principal.application_id,
                    permission_level=WarehousePermissionLevel.CAN_USE,
                )
            ],
        )
        print(f"Warehouse: CAN_USE on {settings.sql_warehouse}")

        statements = grant_statements(
            principal.application_id, settings.gold_schema, settings.glossary_table
        )
    else:
        statements = dataops_statements(principal.application_id, dataops_settings().tools_schema)
    for statement in statements:
        result = w.statement_execution.execute_statement(
            statement, warehouse.id, wait_timeout="50s"
        )
        if result.status.error:
            raise SystemExit(f"Grant failed: {result.status.error.message}")
        print("Granted:", statement.split(" TO ")[0])

    path = Path.home() / ".databrickscfg"
    config = configparser.ConfigParser()
    config.read(path)
    if config.has_section(name):
        print(f"Profile {name} already exists; the secret was not changed.")
        return
    secret = w.service_principal_secrets_proxy.create(principal.id, lifetime=f"{90 * 24 * 3600}s")
    # Append rather than rewrite, so the rest of the file stays exactly as it was.
    block = (
        f"\n[{name}]\nhost = {w.config.host}\n"
        f"client_id = {principal.application_id}\nclient_secret = {secret.secret}\n"
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(block)
    print(f"Wrote profile {name} to {path.name}. The secret expires in 90 days.")


if __name__ == "__main__":
    main()
