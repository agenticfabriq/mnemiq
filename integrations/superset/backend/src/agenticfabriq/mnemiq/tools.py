"""The extension's MCP tools: registration only. What each tool does is its function in `writes` (the eight that change
Superset) or `reads` (the eight that only read).

Superset registers each under `extensions.agenticfabriq.mnemiq.<name>` (`superset/core/mcp/core_mcp_injection.py`,
`create_tool_decorator`) and wraps it in `mcp_auth_hook`, which runs it as the caller its token names. Each is gated by
a stock class permission with the method `write` (a read tool: `read`), so Superset's own RBAC (`can_write` or
`can_read` on Chart, Dataset or Dashboard) and the per-resource token scopes (`superset:chart:write` and the like)
govern it, and no role is granted anything
new. A tool takes one `request` object, as Superset's own tools do.

The names are mnemiq's `mnemiq.superset.extension.EXTENSION_TOOLS`; mnemiq calls them by those names.
"""

from __future__ import annotations

from typing import Any

from superset_core.mcp.decorators import tool

from agenticfabriq.mnemiq import reads, writes


@tool(name="create_dashboard", class_permission_name="Dashboard", method_permission_name="write",
      description="Create an unpublished, empty dashboard owned by the caller. request: {title, marker}.")
def create_dashboard(request: dict[str, Any]) -> dict[str, Any]:
    return writes.create_dashboard(request)


@tool(name="create_dataset", class_permission_name="Dataset", method_permission_name="write",
      description="Create a dataset over a table, or over sql when given, for a dashboard, with a build marker, "
                  "and as editors the caller and the dashboard's users whose grants already reach it. "
                  "request: {database_id, schema, table_name, sql?, description?, dashboard_id, marker}.")
def create_dataset(request: dict[str, Any]) -> dict[str, Any]:
    return writes.create_dataset(request)


@tool(name="create_chart", class_permission_name="Chart", method_permission_name="write",
      description="Create a chart for a dashboard, after checking its query runs, in one of two shapes. "
                  "request: {dataset_id, slice_name, dashboard_id, marker} and either {viz_type, params} "
                  "(a funnel or sankey) or {config, set?} (MCP's chart config, and format keys to merge).")
def create_chart(request: dict[str, Any]) -> dict[str, Any]:
    return writes.create_chart(request)


@tool(name="patch_chart", class_permission_name="Chart", method_permission_name="write",
      description="Set and unset named params keys of a chart, keeping every other key. "
                  "request: {chart_id, set, unset, expect_changed_on}.")
def patch_chart(request: dict[str, Any]) -> dict[str, Any]:
    return writes.patch_chart(request)


@tool(name="add_saved_metric", class_permission_name="Dataset", method_permission_name="write",
      description="Add one aggregating saved metric to a dataset, keeping its others. "
                  "request: {dataset_id, metric, expect_changed_on}.")
def add_saved_metric(request: dict[str, Any]) -> dict[str, Any]:
    return writes.add_saved_metric(request)


@tool(name="delete_dataset", class_permission_name="Dataset", method_permission_name="write",
      description="Move a dataset a build made for a dashboard to the trash once no chart uses it. "
                  "request: {dataset_id, dashboard_id}.")
def delete_dataset(request: dict[str, Any]) -> dict[str, Any]:
    return writes.delete_dataset(request)


@tool(name="set_dataset_sql", class_permission_name="Dataset", method_permission_name="write",
      description="Replace the SQL of a virtual dataset a build made, once its SQL is still the SQL expected. "
                  "request: {dataset_id, dashboard_id, marker, expected_sql, sql}.")
def set_dataset_sql(request: dict[str, Any]) -> dict[str, Any]:
    return writes.set_dataset_sql(request)


@tool(name="set_layout", class_permission_name="Dashboard", method_permission_name="write",
      description="Write a dashboard's layout and with it its charts, keeping its filters and tabs. "
                  "request: {dashboard_id, positions, add_chart_ids, remove_chart_ids, expect_changed_on}.")
def set_layout(request: dict[str, Any]) -> dict[str, Any]:
    return writes.set_layout(request)


@tool(name="dataset_metrics", class_permission_name="Dataset", method_permission_name="read",
      description="Every saved metric of the datasets the caller may access, with its currency and certification. "
                  "request: {dataset_ids} (at most 20).")
def dataset_metrics(request: dict[str, Any]) -> dict[str, Any]:
    return reads.dataset_metrics(request)


@tool(name="editors_of", class_permission_name="Chart", method_permission_name="read",
      description="The editors' labels of the charts, datasets and dashboards the caller may read, and whether the "
                  "caller edits each dashboard. request: {chart_ids, dataset_ids, dashboard_ids}.")
def editors_of(request: dict[str, Any]) -> dict[str, Any]:
    return reads.editors_of(request)


@tool(name="get_layout", class_permission_name="Dashboard", method_permission_name="read",
      description="A dashboard's stored layout as text, with its changed_on, when the caller may read it. "
                  "request: {dashboard_id}.")
def get_layout(request: dict[str, Any]) -> dict[str, Any]:
    return reads.get_layout(request)


@tool(name="row_rules", class_permission_name="Dataset", method_permission_name="read",
      description="Whether any row rule applies to the caller on each dataset the caller may access. "
                  "request: {dataset_ids}.")
def row_rules(request: dict[str, Any]) -> dict[str, Any]:
    return reads.row_rules(request)


@tool(name="table_rules", class_permission_name="Dataset", method_permission_name="read",
      description="Whether any row rule applies to the caller on each table, as Superset looks up the rules of a "
                  "statement that reads it. request: {database_id, schema, tables} (at most 50 names).")
def table_rules(request: dict[str, Any]) -> dict[str, Any]:
    return reads.table_rules(request)


@tool(name="tables_read", class_permission_name="Dataset", method_permission_name="read",
      description="The tables Superset's own access check reads in one statement, each qualified as Superset's "
                  "executor qualifies a table it applies row rules to. request: {database_id, schema, sql}.")
def tables_read(request: dict[str, Any]) -> dict[str, Any]:
    return reads.tables_read(request)


@tool(name="session_binding", class_permission_name="Dataset", method_permission_name="read",
      description="Whether the caller's session on an Oracle database, as Superset opens it for their statements, "
                  "logs in as a schema, keeps it as its current schema and reached a service; only whether. "
                  "request: {database_id, service, schema}.")
def session_binding(request: dict[str, Any]) -> dict[str, Any]:
    return reads.session_binding(request)


@tool(name="catalogue_read", class_permission_name="Dataset", method_permission_name="read",
      description="One kind of the Oracle data dictionary's catalogue of the schema the caller's session logs in as "
                  "(its functions, what the names a statement calls reach through a synonym, what its qualified "
                  "calls reach, or the virtual columns of the tables the caller may read), read by fixed statements, "
                  "a page at a time. request: {database_id, schema, kind, names?, calls?, after?}.")
def catalogue_read(request: dict[str, Any]) -> dict[str, Any]:
    return reads.catalogue_read(request)
