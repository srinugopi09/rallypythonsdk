"""
Rally AI Agent Tools — v2 (Sub-Agent Architecture)
====================================================

Architecture:
    Orchestrator (lightweight router, no Rally tools in context)
      ├── ToolRegistry       — searchable index for routing decisions
      ├── StoryAgent         — User Story CRUD, queries, children, ranking
      ├── DefectAgent        — Defect CRUD, queries
      ├── TaskAgent          — Task CRUD, queries
      ├── PortfolioAgent     — Features, Initiatives, Themes
      ├── TestAgent          — Test Cases, Results, Sets
      ├── PlanningAgent      — Iterations, Releases, assignments
      ├── CollaborationAgent — Attachments, Tags, Discussions, Users
      └── ReportingAgent     — Burndown, velocity, revision history

    Why sub-agents instead of tool-search?
    ───────────────────────────────────────
    • Tool-search still injects definitions INTO the main context after lookup
    • Sub-agents keep all tool definitions in ISOLATED contexts (zero bloat on orchestrator)
    • Sub-agents enable TRUE parallelization — independent queries run concurrently
    • Each sub-agent is a domain expert with only its relevant tools loaded

Requirements:
    pip install pyral google-adk

Usage with Google ADK:
    from rally_tools_v2 import create_rally_orchestrator
    agent = create_rally_orchestrator(api_key="_your_key", workspace="WS", project="Proj")
"""

from __future__ import annotations
import os
import json
import logging
import asyncio
from typing import Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from pyral import Rally

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# PART 1 — RALLY CONNECTION (Shared singleton)
# ═══════════════════════════════════════════════════════════════════════════

class RallyConnection:
    """
    Thread-safe Rally connection singleton shared by all sub-agents.

    Sub-agents never create their own connections — they receive this shared
    instance.  The pyral library is itself thread-safe for read operations;
    writes are serialized through a lock.
    """

    _instance: Optional["RallyConnection"] = None
    _lock = None  # initialized lazily

    def __init__(
        self,
        server: str = "rally1.rallydev.com",
        api_key: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        workspace: Optional[str] = None,
        project: Optional[str] = None,
    ):
        connect_args = {"server": server}
        if api_key:
            connect_args["apikey"] = api_key
        else:
            connect_args["user"] = username
            connect_args["password"] = password
        if workspace:
            connect_args["workspace"] = workspace
        if project:
            connect_args["project"] = project

        self.rally = Rally(**connect_args)
        self._write_lock = asyncio.Lock()
        logger.info("RallyConnection established → %s", server)

    @classmethod
    def get_or_create(cls, **kwargs) -> "RallyConnection":
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance


# ═══════════════════════════════════════════════════════════════════════════
# PART 2 — SERIALIZATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _serialize(obj: Any) -> dict | str | None:
    """Convert a pyral entity into a plain dict."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    result = {}
    for attr in dir(obj):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(obj, attr)
            if callable(val):
                continue
            if hasattr(val, "ref"):
                result[attr] = {"_ref": val.ref, "Name": getattr(val, "Name", None)}
            elif isinstance(val, (str, int, float, bool, type(None))):
                result[attr] = val
            elif isinstance(val, list):
                result[attr] = [_serialize(v) for v in val[:20]]
            else:
                result[attr] = str(val)
        except Exception:
            pass
    return result


def _to_list(response, max_items: int = 200) -> list[dict]:
    """Iterate a RallyRESTResponse into a list of dicts."""
    items = []
    for i, item in enumerate(response):
        if i >= max_items:
            break
        items.append(_serialize(item))
    return items


def _clean(data: dict) -> dict:
    return {k: v for k, v in data.items() if v is not None}


# ═══════════════════════════════════════════════════════════════════════════
# PART 3 — TOOL REGISTRY (Lightweight search index for the orchestrator)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ToolEntry:
    """A single tool in the registry — metadata only, no implementation."""
    name: str
    agent: str             # which sub-agent owns this tool
    description: str       # what it does (plain English)
    keywords: list[str]    # for search matching
    parameters: dict       # JSON-Schema of parameters


@dataclass
class ToolRegistry:
    """
    Searchable index of ALL available tools.

    The orchestrator uses this to decide WHICH sub-agent(s) to invoke
    without ever loading the actual tool implementations into its context.

    Why this beats tool-search-as-a-tool:
      • The registry is ~3 KB of metadata vs ~50 KB of full definitions
      • Searching returns agent names, not tool code
      • The orchestrator never sees function signatures
    """

    entries: list[ToolEntry] = field(default_factory=list)

    def register(self, entry: ToolEntry):
        self.entries.append(entry)

    def search(self, query: str, top_k: int = 5) -> list[ToolEntry]:
        """
        Find tools matching a natural-language query.

        Uses keyword overlap scoring.  In production you could replace this
        with an embedding-based search for better semantic matching.

        Args:
            query: Natural-language description of what the user wants.
            top_k: Maximum results to return.

        Returns:
            List of ToolEntry objects sorted by relevance.
        """
        query_tokens = set(query.lower().split())
        scored = []
        for entry in self.entries:
            kw_set = set(k.lower() for k in entry.keywords)
            desc_tokens = set(entry.description.lower().split())
            # Score = keyword hits (×3) + description word overlap
            score = len(query_tokens & kw_set) * 3 + len(query_tokens & desc_tokens)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_k]]

    def get_agents_for_query(self, query: str) -> list[str]:
        """Return the set of sub-agent names needed for a query."""
        matches = self.search(query, top_k=10)
        return list(dict.fromkeys(e.agent for e in matches))  # unique, ordered

    def get_tools_for_agent(self, agent_name: str) -> list[ToolEntry]:
        """Return all tools belonging to a specific sub-agent."""
        return [e for e in self.entries if e.agent == agent_name]

    def list_agents(self) -> list[dict]:
        """Return a summary of all agents and their tool counts."""
        agent_map: dict[str, list[str]] = {}
        for e in self.entries:
            agent_map.setdefault(e.agent, []).append(e.name)
        return [{"agent": a, "tool_count": len(t), "tools": t}
                for a, t in agent_map.items()]


def build_registry() -> ToolRegistry:
    """Construct the full tool registry with all Rally tools."""
    registry = ToolRegistry()

    # ── Story Agent ──
    for name, desc, kw, params in [
        ("create_user_story",
         "Create a new User Story in Rally",
         ["story", "user story", "create", "add", "new", "requirement", "backlog"],
         {"name": "str", "description?": "str", "owner?": "str",
          "schedule_state?": "str", "plan_estimate?": "float",
          "iteration?": "str", "release?": "str", "tags?": "list[str]",
          "custom_fields?": "dict"}),
        ("get_user_story",
         "Get a User Story by FormattedID",
         ["story", "user story", "get", "read", "fetch", "US"],
         {"formatted_id": "str"}),
        ("update_user_story",
         "Update fields on an existing User Story",
         ["story", "user story", "update", "edit", "modify", "change"],
         {"formatted_id": "str", "**fields": "any"}),
        ("delete_user_story",
         "Delete a User Story",
         ["story", "user story", "delete", "remove"],
         {"formatted_id": "str"}),
        ("query_user_stories",
         "Search and filter User Stories by state, iteration, release, owner, tags",
         ["story", "stories", "query", "search", "find", "list", "filter", "backlog"],
         {"query?": "str", "schedule_state?": "str", "iteration?": "str",
          "release?": "str", "owner?": "str", "tags?": "list[str]",
          "max_results?": "int"}),
        ("get_user_story_children",
         "Get child stories of a parent story",
         ["story", "children", "child", "sub-stories", "hierarchy"],
         {"formatted_id": "str"}),
        ("get_user_story_tasks",
         "Get all tasks for a user story",
         ["story", "tasks", "work breakdown"],
         {"formatted_id": "str"}),
        ("rank_artifact_above",
         "Rank a story above another in the backlog",
         ["rank", "reorder", "prioritize", "above", "backlog"],
         {"artifact_id": "str", "reference_id": "str"}),
        ("rank_artifact_below",
         "Rank a story below another in the backlog",
         ["rank", "reorder", "prioritize", "below", "backlog"],
         {"artifact_id": "str", "reference_id": "str"}),
        ("add_predecessor",
         "Add a predecessor dependency between stories",
         ["dependency", "predecessor", "blocked by", "depends on"],
         {"story_id": "str", "predecessor_id": "str"}),
        ("remove_predecessor",
         "Remove a predecessor dependency",
         ["dependency", "predecessor", "unblock", "remove"],
         {"story_id": "str", "predecessor_id": "str"}),
        ("get_predecessors",
         "List all predecessors of a story",
         ["dependency", "predecessor", "blocked by", "depends on"],
         {"story_id": "str"}),
        ("get_successors",
         "List all successors of a story",
         ["dependency", "successor", "blocks", "blocking"],
         {"story_id": "str"}),
    ]:
        registry.register(ToolEntry(name=name, agent="StoryAgent",
                                    description=desc, keywords=kw, parameters=params))

    # ── Defect Agent ──
    for name, desc, kw, params in [
        ("create_defect",
         "Create a new Defect (bug) in Rally",
         ["defect", "bug", "create", "add", "new", "issue"],
         {"name": "str", "description?": "str", "severity?": "str",
          "priority?": "str", "owner?": "str", "state?": "str"}),
        ("get_defect",
         "Get a Defect by FormattedID",
         ["defect", "bug", "get", "read", "fetch", "DE"],
         {"formatted_id": "str"}),
        ("update_defect",
         "Update fields on an existing Defect",
         ["defect", "bug", "update", "edit", "modify", "fix"],
         {"formatted_id": "str", "**fields": "any"}),
        ("delete_defect",
         "Delete a Defect",
         ["defect", "bug", "delete", "remove"],
         {"formatted_id": "str"}),
        ("query_defects",
         "Search and filter Defects by state, severity, priority, owner",
         ["defect", "defects", "bugs", "query", "search", "find", "list", "filter"],
         {"state?": "str", "severity?": "str", "priority?": "str",
          "owner?": "str", "max_results?": "int"}),
    ]:
        registry.register(ToolEntry(name=name, agent="DefectAgent",
                                    description=desc, keywords=kw, parameters=params))

    # ── Task Agent ──
    for name, desc, kw, params in [
        ("create_task",
         "Create a Task under a User Story or Defect",
         ["task", "create", "add", "new", "work item", "sub-task"],
         {"name": "str", "work_product": "str", "estimate?": "float",
          "state?": "str", "owner?": "str"}),
        ("get_task",
         "Get a Task by FormattedID",
         ["task", "get", "read", "fetch", "TA"],
         {"formatted_id": "str"}),
        ("update_task",
         "Update fields on a Task",
         ["task", "update", "edit", "modify", "hours", "estimate", "todo"],
         {"formatted_id": "str", "**fields": "any"}),
        ("delete_task",
         "Delete a Task",
         ["task", "delete", "remove"],
         {"formatted_id": "str"}),
        ("query_tasks",
         "Search and filter Tasks",
         ["task", "tasks", "query", "search", "find", "list"],
         {"state?": "str", "owner?": "str", "iteration?": "str"}),
    ]:
        registry.register(ToolEntry(name=name, agent="TaskAgent",
                                    description=desc, keywords=kw, parameters=params))

    # ── Portfolio Agent ──
    for name, desc, kw, params in [
        ("create_feature",
         "Create a Feature (Portfolio Item)",
         ["feature", "portfolio", "create", "add", "epic"],
         {"name": "str", "description?": "str", "owner?": "str", "parent?": "str"}),
        ("get_feature", "Get a Feature by FormattedID",
         ["feature", "get", "read", "F"], {"formatted_id": "str"}),
        ("update_feature", "Update a Feature",
         ["feature", "update", "edit"], {"formatted_id": "str", "**fields": "any"}),
        ("delete_feature", "Delete a Feature",
         ["feature", "delete", "remove"], {"formatted_id": "str"}),
        ("query_features", "Search Features",
         ["feature", "features", "query", "search", "portfolio"],
         {"state?": "str", "owner?": "str", "release?": "str"}),
        ("get_feature_user_stories", "Get stories under a Feature",
         ["feature", "stories", "children", "breakdown"],
         {"formatted_id": "str"}),
        ("create_initiative", "Create an Initiative",
         ["initiative", "create", "add", "portfolio", "strategic"],
         {"name": "str", "description?": "str", "owner?": "str"}),
        ("get_initiative", "Get an Initiative by FormattedID",
         ["initiative", "get", "read", "I"], {"formatted_id": "str"}),
        ("update_initiative", "Update an Initiative",
         ["initiative", "update", "edit"], {"formatted_id": "str", "**fields": "any"}),
        ("delete_initiative", "Delete an Initiative",
         ["initiative", "delete", "remove"], {"formatted_id": "str"}),
        ("query_initiatives", "Search Initiatives",
         ["initiative", "initiatives", "query", "search"],
         {"state?": "str", "owner?": "str"}),
        ("create_theme", "Create a Theme",
         ["theme", "create", "add", "portfolio", "strategic"],
         {"name": "str", "description?": "str"}),
        ("get_theme", "Get a Theme by FormattedID",
         ["theme", "get", "read", "TH"], {"formatted_id": "str"}),
        ("update_theme", "Update a Theme",
         ["theme", "update", "edit"], {"formatted_id": "str", "**fields": "any"}),
        ("delete_theme", "Delete a Theme",
         ["theme", "delete", "remove"], {"formatted_id": "str"}),
        ("query_themes", "Search Themes",
         ["theme", "themes", "query", "search"], {"query?": "str"}),
    ]:
        registry.register(ToolEntry(name=name, agent="PortfolioAgent",
                                    description=desc, keywords=kw, parameters=params))

    # ── Test Agent ──
    for name, desc, kw, params in [
        ("create_test_case",
         "Create a Test Case",
         ["test", "test case", "create", "QA", "quality"],
         {"name": "str", "work_product?": "str", "method?": "str",
          "test_type?": "str", "priority?": "str"}),
        ("get_test_case", "Get a Test Case by FormattedID",
         ["test", "test case", "get", "TC"], {"formatted_id": "str"}),
        ("update_test_case", "Update a Test Case",
         ["test", "test case", "update", "edit"], {"formatted_id": "str", "**fields": "any"}),
        ("delete_test_case", "Delete a Test Case",
         ["test", "test case", "delete"], {"formatted_id": "str"}),
        ("query_test_cases", "Search Test Cases",
         ["test", "test cases", "query", "search", "QA"],
         {"method?": "str", "owner?": "str"}),
        ("add_test_case_result",
         "Record a Test Case Result (Pass/Fail/Blocked)",
         ["test", "result", "verdict", "pass", "fail", "execute"],
         {"test_case_id": "str", "verdict": "str", "build?": "str", "notes?": "str"}),
        ("query_test_case_results", "Search Test Case Results",
         ["test", "results", "query", "verdicts"],
         {"test_case_id?": "str", "verdict?": "str"}),
        ("create_test_set", "Create a Test Set",
         ["test set", "create", "test suite"], {"name": "str", "iteration?": "str"}),
        ("get_test_set", "Get a Test Set",
         ["test set", "get", "TS"], {"formatted_id": "str"}),
        ("query_test_sets", "Search Test Sets",
         ["test set", "test sets", "query"], {"query?": "str"}),
    ]:
        registry.register(ToolEntry(name=name, agent="TestAgent",
                                    description=desc, keywords=kw, parameters=params))

    # ── Planning Agent ──
    for name, desc, kw, params in [
        ("create_iteration",
         "Create an Iteration (Sprint)",
         ["iteration", "sprint", "create", "add", "timebox"],
         {"name": "str", "start_date": "str", "end_date": "str", "state?": "str"}),
        ("get_iteration", "Get an Iteration by name",
         ["iteration", "sprint", "get", "read"],
         {"name": "str"}),
        ("update_iteration", "Update an Iteration",
         ["iteration", "sprint", "update", "edit"],
         {"name": "str", "**fields": "any"}),
        ("query_iterations", "Search Iterations",
         ["iteration", "iterations", "sprints", "query", "search"],
         {"state?": "str", "project?": "str"}),
        ("get_current_iteration",
         "Get the currently active iteration/sprint",
         ["current", "active", "iteration", "sprint", "today", "now"],
         {}),
        ("get_iteration_stories", "Get all stories in an iteration",
         ["iteration", "sprint", "stories", "scope"],
         {"iteration_name": "str"}),
        ("create_release", "Create a Release",
         ["release", "create", "add", "ship", "deploy"],
         {"name": "str", "start_date": "str", "release_date": "str"}),
        ("get_release", "Get a Release by name",
         ["release", "get", "read"], {"name": "str"}),
        ("update_release", "Update a Release",
         ["release", "update", "edit"], {"name": "str", "**fields": "any"}),
        ("query_releases", "Search Releases",
         ["release", "releases", "query", "search"],
         {"state?": "str"}),
        ("assign_to_iteration",
         "Assign an artifact to an iteration/sprint",
         ["assign", "iteration", "sprint", "schedule", "plan"],
         {"formatted_id": "str", "iteration_name": "str"}),
        ("assign_to_release",
         "Assign an artifact to a release",
         ["assign", "release", "schedule", "plan"],
         {"formatted_id": "str", "release_name": "str"}),
        ("assign_owner",
         "Assign an owner to any artifact",
         ["assign", "owner", "team member", "delegate"],
         {"formatted_id": "str", "owner_name_or_email": "str"}),
        ("move_story_to_state",
         "Change a story's schedule state",
         ["state", "transition", "move", "progress", "accept", "complete"],
         {"formatted_id": "str", "schedule_state": "str"}),
        ("block_artifact", "Mark an artifact as blocked",
         ["block", "blocked", "impediment"],
         {"formatted_id": "str", "reason": "str"}),
        ("unblock_artifact", "Remove blocked status",
         ["unblock", "clear", "impediment"],
         {"formatted_id": "str"}),
    ]:
        registry.register(ToolEntry(name=name, agent="PlanningAgent",
                                    description=desc, keywords=kw, parameters=params))

    # ── Collaboration Agent ──
    for name, desc, kw, params in [
        ("add_attachment",
         "Upload and attach a file to a Rally artifact",
         ["attachment", "upload", "file", "attach", "document"],
         {"artifact_id": "str", "file_path": "str"}),
        ("get_attachments", "List all attachments on an artifact",
         ["attachment", "attachments", "list", "files"],
         {"artifact_id": "str"}),
        ("download_attachment", "Download an attachment from an artifact",
         ["attachment", "download", "file", "save"],
         {"artifact_id": "str", "filename": "str", "save_path": "str"}),
        ("create_tag", "Create a new tag",
         ["tag", "label", "create"], {"name": "str"}),
        ("query_tags", "Search tags",
         ["tag", "tags", "labels", "search"], {"name_contains?": "str"}),
        ("add_tags_to_artifact", "Add tags to an artifact",
         ["tag", "add", "label"], {"artifact_id": "str", "tag_names": "list[str]"}),
        ("remove_tags_from_artifact", "Remove tags from an artifact",
         ["tag", "remove", "untag"], {"artifact_id": "str", "tag_names": "list[str]"}),
        ("add_discussion_post", "Add a comment to any artifact",
         ["discussion", "comment", "post", "note", "reply"],
         {"artifact_id": "str", "text": "str"}),
        ("get_discussion_posts", "Get all comments on an artifact",
         ["discussion", "comments", "posts", "conversation"],
         {"artifact_id": "str"}),
        ("get_current_user", "Get authenticated user profile",
         ["user", "me", "profile", "whoami"], {}),
        ("get_user_by_name", "Find user by display name",
         ["user", "find", "search", "name"],
         {"name": "str"}),
        ("get_user_by_email", "Find user by email",
         ["user", "find", "search", "email"],
         {"email": "str"}),
        ("query_users", "Query users",
         ["user", "users", "team", "members", "query"],
         {"query?": "str"}),
        ("get_team_members", "Get team members for a project",
         ["team", "members", "people", "project"],
         {"project_name?": "str"}),
        ("get_workspace", "Get current workspace info",
         ["workspace", "context", "current"], {}),
        ("get_workspaces", "List all accessible workspaces",
         ["workspace", "workspaces", "list"], {}),
        ("get_project", "Get project by name",
         ["project", "context", "current"], {"name?": "str"}),
        ("get_projects", "List all projects",
         ["project", "projects", "list"], {"workspace?": "str"}),
        ("switch_workspace", "Switch active workspace",
         ["workspace", "switch", "change", "context"],
         {"workspace_name": "str"}),
        ("switch_project", "Switch active project",
         ["project", "switch", "change", "context"],
         {"project_name": "str"}),
    ]:
        registry.register(ToolEntry(name=name, agent="CollaborationAgent",
                                    description=desc, keywords=kw, parameters=params))

    # ── Reporting Agent ──
    for name, desc, kw, params in [
        ("get_iteration_burndown_data",
         "Get burndown statistics for an iteration",
         ["burndown", "iteration", "sprint", "metrics", "report", "progress"],
         {"iteration_name": "str"}),
        ("get_velocity_data",
         "Get velocity data for recent iterations",
         ["velocity", "report", "metrics", "trend", "capacity"],
         {"num_iterations?": "int"}),
        ("get_revision_history",
         "Get change history for an artifact",
         ["revision", "history", "changes", "audit", "log"],
         {"artifact_id": "str"}),
        ("search_artifacts",
         "Search across all artifact types by name",
         ["search", "find", "lookup", "across", "all", "global"],
         {"search_text": "str", "max_results?": "int"}),
        ("get_artifact",
         "Get any artifact by FormattedID (auto-detects type)",
         ["get", "artifact", "any", "fetch", "lookup"],
         {"formatted_id": "str"}),
        ("get_allowed_values",
         "Get valid values for any field on an entity type",
         ["allowed", "values", "valid", "enum", "options", "schema"],
         {"entity_type": "str", "field_name": "str"}),
        ("get_entity_type_info",
         "Get schema definition for a Rally entity type",
         ["schema", "type", "definition", "metadata", "fields"],
         {"entity_type": "str"}),
        ("bulk_create_user_stories",
         "Create multiple user stories at once",
         ["bulk", "batch", "create", "stories", "multiple"],
         {"stories": "list[dict]"}),
        ("bulk_update_artifacts",
         "Update multiple artifacts at once",
         ["bulk", "batch", "update", "multiple", "mass"],
         {"updates": "list[dict]"}),
        ("create_defect_suite", "Create a DefectSuite",
         ["defect suite", "create"], {"name": "str"}),
        ("query_milestones", "Query Milestones",
         ["milestone", "milestones", "query"], {"query?": "str"}),
        ("query_changesets", "Query SCM Changesets linked to artifacts",
         ["changeset", "commit", "SCM", "code change"],
         {"artifact_id?": "str"}),
    ]:
        registry.register(ToolEntry(name=name, agent="ReportingAgent",
                                    description=desc, keywords=kw, parameters=params))

    return registry


# ═══════════════════════════════════════════════════════════════════════════
# PART 4 — SHARED HELPERS (Used by sub-agents)
# ═══════════════════════════════════════════════════════════════════════════

class RallyHelpers:
    """Shared reference-resolution helpers injected into every sub-agent."""

    def __init__(self, conn: RallyConnection):
        self.rally = conn.rally

    # ── Reference lookups ──

    def find_iteration_ref(self, name: str) -> str:
        r = self.rally.get("Iteration", fetch="ObjectID", query=f'Name = "{name}"')
        return r.next().ref

    def find_release_ref(self, name: str) -> str:
        r = self.rally.get("Release", fetch="ObjectID", query=f'Name = "{name}"')
        return r.next().ref

    def find_project_ref(self, name: str) -> str:
        r = self.rally.get("Project", fetch="ObjectID", query=f'Name = "{name}"')
        return r.next().ref

    def find_artifact_ref(self, entity_type: str, fid: str) -> str:
        r = self.rally.get(entity_type, fetch="ObjectID", query=f'FormattedID = "{fid}"')
        return r.next().ref

    def find_artifact_ref_auto(self, fid: str) -> str:
        return self.find_artifact_ref(self.infer_type(fid), fid)

    def find_or_create_tag(self, name: str) -> str:
        try:
            r = self.rally.get("Tag", fetch="ObjectID", query=f'Name = "{name}"')
            return r.next().ref
        except Exception:
            tag = self.rally.create("Tag", {"Name": name})
            return tag.ref

    def get_artifact_object(self, fid: str):
        t = self.infer_type(fid)
        r = self.rally.get(t, fetch=True, query=f'FormattedID = "{fid}"')
        return r.next()

    def resolve_fields(self, fields: dict) -> dict:
        resolved = {}
        for k, v in fields.items():
            if k == "Iteration" and isinstance(v, str):
                resolved[k] = self.find_iteration_ref(v)
            elif k == "Release" and isinstance(v, str):
                resolved[k] = self.find_release_ref(v)
            elif k == "Project" and isinstance(v, str):
                resolved[k] = self.find_project_ref(v)
            elif k == "Tags" and isinstance(v, list):
                resolved[k] = [self.find_or_create_tag(t) for t in v]
            else:
                resolved[k] = v
        return resolved

    # ── Type inference ──

    PREFIX_MAP = {
        "US": "UserStory", "S": "UserStory", "DE": "Defect", "TA": "Task",
        "TC": "TestCase", "TS": "TestSet", "F": "PortfolioItem/Feature",
        "I": "PortfolioItem/Initiative", "TH": "PortfolioItem/Theme",
        "DS": "DefectSuite",
    }

    @classmethod
    def infer_type(cls, fid: str) -> str:
        prefix = ""
        for c in fid:
            if c.isdigit():
                break
            prefix += c
        t = cls.PREFIX_MAP.get(prefix)
        if not t:
            raise ValueError(f"Unknown prefix '{prefix}' in FormattedID '{fid}'")
        return t

    @staticmethod
    def guess_content_type(path: str) -> str:
        ext_map = {
            ".pdf": "application/pdf", ".png": "image/png",
            ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".gif": "image/gif", ".txt": "text/plain",
            ".csv": "text/csv", ".json": "application/json",
            ".xml": "application/xml", ".html": "text/html",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".zip": "application/zip",
        }
        ext = os.path.splitext(path)[1].lower()
        return ext_map.get(ext, "application/octet-stream")


# ═══════════════════════════════════════════════════════════════════════════
# PART 5 — SUB-AGENT IMPLEMENTATIONS
# ═══════════════════════════════════════════════════════════════════════════

class BaseAgent:
    """Base class for all Rally sub-agents."""
    name: str = "BaseAgent"

    def __init__(self, conn: RallyConnection):
        self.conn = conn
        self.rally = conn.rally
        self.h = RallyHelpers(conn)


# ─── STORY AGENT ──────────────────────────────────────────────────────────

class StoryAgent(BaseAgent):
    """Handles User Story CRUD, queries, hierarchy, ranking, dependencies."""
    name = "StoryAgent"

    def create_user_story(
        self, name: str, description: str = None, owner: str = None,
        schedule_state: str = "Defined", plan_estimate: float = None,
        iteration: str = None, release: str = None, project: str = None,
        parent: str = None, portfolio_item: str = None,
        tags: list[str] = None, notes: str = None,
        blocked: bool = False, blocked_reason: str = None,
        ready: bool = False, custom_fields: dict = None,
    ) -> dict:
        """Create a new User Story with all standard and custom fields."""
        data = _clean({
            "Name": name, "Description": description,
            "ScheduleState": schedule_state, "PlanEstimate": plan_estimate,
            "Notes": notes, "Blocked": blocked,
            "BlockedReason": blocked_reason, "Ready": ready,
        })
        if owner:       data["Owner"] = owner
        if iteration:   data["Iteration"] = self.h.find_iteration_ref(iteration)
        if release:     data["Release"] = self.h.find_release_ref(release)
        if project:     data["Project"] = self.h.find_project_ref(project)
        if parent:      data["Parent"] = self.h.find_artifact_ref("HierarchicalRequirement", parent)
        if portfolio_item:
            data["PortfolioItem"] = self.h.find_artifact_ref("PortfolioItem/Feature", portfolio_item)
        if tags:        data["Tags"] = [self.h.find_or_create_tag(t) for t in tags]
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("UserStory", data))

    def get_user_story(self, formatted_id: str, fetch_fields: list[str] = None) -> dict:
        """Get a User Story by FormattedID (e.g. US123)."""
        fetch = True if not fetch_fields else ",".join(fetch_fields)
        r = self.rally.get("UserStory", fetch=fetch, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def update_user_story(self, formatted_id: str, **fields) -> dict:
        """Update any fields on an existing User Story."""
        s = self.rally.get("UserStory", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": s.ObjectID}
        data.update(self.h.resolve_fields(fields))
        return _serialize(self.rally.update("UserStory", data))

    def delete_user_story(self, formatted_id: str) -> str:
        """Delete a User Story."""
        s = self.rally.get("UserStory", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("UserStory", s.ObjectID)
        return f"Deleted {formatted_id}"

    def query_user_stories(
        self, query: str = None, schedule_state: str = None,
        iteration: str = None, release: str = None, owner: str = None,
        project: str = None, tags: list[str] = None,
        order: str = "FormattedID", fetch_fields: list[str] = None,
        max_results: int = 200,
    ) -> list[dict]:
        """Search User Stories with rich filters."""
        conds = []
        if query:          conds.append(query)
        if schedule_state: conds.append(f'ScheduleState = "{schedule_state}"')
        if iteration:      conds.append(f'Iteration.Name = "{iteration}"')
        if release:        conds.append(f'Release.Name = "{release}"')
        if owner:          conds.append(f'Owner.Name = "{owner}"')
        if tags:
            for t in tags: conds.append(f'Tags.Name = "{t}"')
        fetch = True if not fetch_fields else ",".join(fetch_fields)
        kw = {"fetch": fetch, "order": order}
        if conds:   kw["query"] = conds
        if project: kw["project"] = project
        return _to_list(self.rally.get("UserStory", **kw), max_results)

    def get_user_story_children(self, formatted_id: str) -> list[dict]:
        """Get child stories of a parent."""
        return self.query_user_stories(query=f'Parent.FormattedID = "{formatted_id}"')

    def get_user_story_tasks(self, formatted_id: str) -> list[dict]:
        """Get tasks under a story."""
        r = self.rally.get("Task", fetch=True, query=f'WorkProduct.FormattedID = "{formatted_id}"')
        return _to_list(r)

    def rank_artifact_above(self, artifact_id: str, reference_id: str) -> str:
        """Rank artifact above another in backlog."""
        self.rally.rankAbove(artifact_id, reference_id)
        return f"Ranked {artifact_id} above {reference_id}"

    def rank_artifact_below(self, artifact_id: str, reference_id: str) -> str:
        """Rank artifact below another in backlog."""
        self.rally.rankBelow(artifact_id, reference_id)
        return f"Ranked {artifact_id} below {reference_id}"

    def add_predecessor(self, story_id: str, predecessor_id: str) -> dict:
        """Add a predecessor dependency."""
        s = self.rally.get("UserStory", fetch="ObjectID,Predecessors", query=f'FormattedID = "{story_id}"').next()
        p = self.rally.get("UserStory", fetch="ObjectID", query=f'FormattedID = "{predecessor_id}"').next()
        existing = []
        try:
            for x in s.Predecessors: existing.append(x.ref)
        except Exception: pass
        existing.append(p.ref)
        return _serialize(self.rally.update("UserStory", {"ObjectID": s.ObjectID, "Predecessors": existing}))

    def remove_predecessor(self, story_id: str, predecessor_id: str) -> dict:
        """Remove a predecessor dependency."""
        s = self.rally.get("UserStory", fetch="ObjectID,Predecessors", query=f'FormattedID = "{story_id}"').next()
        p = self.rally.get("UserStory", fetch="ObjectID", query=f'FormattedID = "{predecessor_id}"').next()
        keep = []
        try:
            for x in s.Predecessors:
                if x.ObjectID != p.ObjectID: keep.append(x.ref)
        except Exception: pass
        return _serialize(self.rally.update("UserStory", {"ObjectID": s.ObjectID, "Predecessors": keep}))

    def get_predecessors(self, story_id: str) -> list[dict]:
        """List predecessors of a story."""
        s = self.rally.get("UserStory", fetch="Predecessors", query=f'FormattedID = "{story_id}"').next()
        results = []
        try:
            for x in s.Predecessors: results.append(_serialize(x))
        except Exception: pass
        return results

    def get_successors(self, story_id: str) -> list[dict]:
        """List successors of a story."""
        s = self.rally.get("UserStory", fetch="Successors", query=f'FormattedID = "{story_id}"').next()
        results = []
        try:
            for x in s.Successors: results.append(_serialize(x))
        except Exception: pass
        return results


# ─── DEFECT AGENT ─────────────────────────────────────────────────────────

class DefectAgent(BaseAgent):
    """Handles Defect CRUD and queries."""
    name = "DefectAgent"

    def create_defect(
        self, name: str, description: str = None, owner: str = None,
        state: str = "Submitted", severity: str = "Major Problem",
        priority: str = "Normal", schedule_state: str = "Defined",
        iteration: str = None, release: str = None, project: str = None,
        found_in_build: str = None, environment: str = None,
        tags: list[str] = None, notes: str = None, custom_fields: dict = None,
    ) -> dict:
        """Create a new Defect."""
        data = _clean({
            "Name": name, "Description": description, "State": state,
            "Severity": severity, "Priority": priority,
            "ScheduleState": schedule_state, "FoundInBuild": found_in_build,
            "Environment": environment, "Notes": notes,
        })
        if owner:     data["Owner"] = owner
        if iteration: data["Iteration"] = self.h.find_iteration_ref(iteration)
        if release:   data["Release"] = self.h.find_release_ref(release)
        if project:   data["Project"] = self.h.find_project_ref(project)
        if tags:      data["Tags"] = [self.h.find_or_create_tag(t) for t in tags]
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("Defect", data))

    def get_defect(self, formatted_id: str) -> dict:
        """Get a Defect by FormattedID."""
        r = self.rally.get("Defect", fetch=True, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def update_defect(self, formatted_id: str, **fields) -> dict:
        """Update a Defect."""
        d = self.rally.get("Defect", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": d.ObjectID}
        data.update(self.h.resolve_fields(fields))
        return _serialize(self.rally.update("Defect", data))

    def delete_defect(self, formatted_id: str) -> str:
        """Delete a Defect."""
        d = self.rally.get("Defect", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("Defect", d.ObjectID)
        return f"Deleted {formatted_id}"

    def query_defects(
        self, query: str = None, state: str = None, severity: str = None,
        priority: str = None, schedule_state: str = None, owner: str = None,
        iteration: str = None, release: str = None,
        order: str = "FormattedID", max_results: int = 200,
    ) -> list[dict]:
        """Search Defects with filters."""
        conds = []
        if query:          conds.append(query)
        if state:          conds.append(f'State = "{state}"')
        if severity:       conds.append(f'Severity = "{severity}"')
        if priority:       conds.append(f'Priority = "{priority}"')
        if schedule_state: conds.append(f'ScheduleState = "{schedule_state}"')
        if owner:          conds.append(f'Owner.Name = "{owner}"')
        if iteration:      conds.append(f'Iteration.Name = "{iteration}"')
        if release:        conds.append(f'Release.Name = "{release}"')
        kw = {"fetch": True, "order": order}
        if conds: kw["query"] = conds
        return _to_list(self.rally.get("Defect", **kw), max_results)


# ─── TASK AGENT ───────────────────────────────────────────────────────────

class TaskAgent(BaseAgent):
    """Handles Task CRUD and queries."""
    name = "TaskAgent"

    def create_task(
        self, name: str, work_product: str, description: str = None,
        owner: str = None, state: str = "Defined", estimate: float = None,
        to_do: float = None, actuals: float = None, iteration: str = None,
        blocked: bool = False, blocked_reason: str = None,
        custom_fields: dict = None,
    ) -> dict:
        """Create a Task under a User Story or Defect."""
        data = _clean({
            "Name": name, "State": state, "Description": description,
            "Estimate": estimate, "ToDo": to_do, "Actuals": actuals,
            "Blocked": blocked, "BlockedReason": blocked_reason,
        })
        data["WorkProduct"] = self.h.find_artifact_ref_auto(work_product)
        if owner:     data["Owner"] = owner
        if iteration: data["Iteration"] = self.h.find_iteration_ref(iteration)
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("Task", data))

    def get_task(self, formatted_id: str) -> dict:
        r = self.rally.get("Task", fetch=True, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def update_task(self, formatted_id: str, **fields) -> dict:
        t = self.rally.get("Task", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": t.ObjectID}
        data.update(self.h.resolve_fields(fields))
        return _serialize(self.rally.update("Task", data))

    def delete_task(self, formatted_id: str) -> str:
        t = self.rally.get("Task", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("Task", t.ObjectID)
        return f"Deleted {formatted_id}"

    def query_tasks(
        self, query: str = None, state: str = None, owner: str = None,
        iteration: str = None, order: str = "FormattedID", max_results: int = 200,
    ) -> list[dict]:
        conds = []
        if query:     conds.append(query)
        if state:     conds.append(f'State = "{state}"')
        if owner:     conds.append(f'Owner.Name = "{owner}"')
        if iteration: conds.append(f'Iteration.Name = "{iteration}"')
        kw = {"fetch": True, "order": order}
        if conds: kw["query"] = conds
        return _to_list(self.rally.get("Task", **kw), max_results)


# ─── PORTFOLIO AGENT ──────────────────────────────────────────────────────

class PortfolioAgent(BaseAgent):
    """Handles Features, Initiatives, Themes (full portfolio hierarchy)."""
    name = "PortfolioAgent"

    # ── Features ──

    def create_feature(self, name: str, description: str = None, owner: str = None,
                       state: str = None, parent: str = None, release: str = None,
                       project: str = None, planned_start_date: str = None,
                       planned_end_date: str = None, tags: list[str] = None,
                       notes: str = None, custom_fields: dict = None) -> dict:
        data = _clean({"Name": name, "Description": description, "Notes": notes,
                       "PlannedStartDate": planned_start_date, "PlannedEndDate": planned_end_date})
        if owner:   data["Owner"] = owner
        if state:   data["State"] = state
        if parent:  data["Parent"] = self.h.find_artifact_ref("PortfolioItem/Initiative", parent)
        if release: data["Release"] = self.h.find_release_ref(release)
        if project: data["Project"] = self.h.find_project_ref(project)
        if tags:    data["Tags"] = [self.h.find_or_create_tag(t) for t in tags]
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("PortfolioItem/Feature", data))

    def get_feature(self, formatted_id: str) -> dict:
        r = self.rally.get("PortfolioItem/Feature", fetch=True, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def update_feature(self, formatted_id: str, **fields) -> dict:
        f = self.rally.get("PortfolioItem/Feature", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": f.ObjectID}
        data.update(self.h.resolve_fields(fields))
        return _serialize(self.rally.update("PortfolioItem/Feature", data))

    def delete_feature(self, formatted_id: str) -> str:
        f = self.rally.get("PortfolioItem/Feature", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("PortfolioItem/Feature", f.ObjectID)
        return f"Deleted {formatted_id}"

    def query_features(self, query: str = None, state: str = None, owner: str = None,
                       release: str = None, order: str = "FormattedID", max_results: int = 200) -> list[dict]:
        conds = []
        if query:   conds.append(query)
        if state:   conds.append(f'State.Name = "{state}"')
        if owner:   conds.append(f'Owner.Name = "{owner}"')
        if release: conds.append(f'Release.Name = "{release}"')
        kw = {"fetch": True, "order": order}
        if conds: kw["query"] = conds
        return _to_list(self.rally.get("PortfolioItem/Feature", **kw), max_results)

    def get_feature_user_stories(self, formatted_id: str) -> list[dict]:
        r = self.rally.get("UserStory", fetch=True, query=f'PortfolioItem.FormattedID = "{formatted_id}"')
        return _to_list(r)

    # ── Initiatives ──

    def create_initiative(self, name: str, description: str = None, owner: str = None,
                          state: str = None, parent: str = None,
                          planned_start_date: str = None, planned_end_date: str = None,
                          tags: list[str] = None, custom_fields: dict = None) -> dict:
        data = _clean({"Name": name, "Description": description,
                       "PlannedStartDate": planned_start_date, "PlannedEndDate": planned_end_date})
        if owner:  data["Owner"] = owner
        if state:  data["State"] = state
        if parent: data["Parent"] = self.h.find_artifact_ref("PortfolioItem/Theme", parent)
        if tags:   data["Tags"] = [self.h.find_or_create_tag(t) for t in tags]
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("PortfolioItem/Initiative", data))

    def get_initiative(self, formatted_id: str) -> dict:
        r = self.rally.get("PortfolioItem/Initiative", fetch=True, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def update_initiative(self, formatted_id: str, **fields) -> dict:
        i = self.rally.get("PortfolioItem/Initiative", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": i.ObjectID}
        data.update(self.h.resolve_fields(fields))
        return _serialize(self.rally.update("PortfolioItem/Initiative", data))

    def delete_initiative(self, formatted_id: str) -> str:
        i = self.rally.get("PortfolioItem/Initiative", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("PortfolioItem/Initiative", i.ObjectID)
        return f"Deleted {formatted_id}"

    def query_initiatives(self, query: str = None, state: str = None, owner: str = None,
                          order: str = "FormattedID", max_results: int = 200) -> list[dict]:
        conds = []
        if query: conds.append(query)
        if state: conds.append(f'State.Name = "{state}"')
        if owner: conds.append(f'Owner.Name = "{owner}"')
        kw = {"fetch": True, "order": order}
        if conds: kw["query"] = conds
        return _to_list(self.rally.get("PortfolioItem/Initiative", **kw), max_results)

    # ── Themes ──

    def create_theme(self, name: str, description: str = None, owner: str = None,
                     state: str = None, custom_fields: dict = None) -> dict:
        data = _clean({"Name": name, "Description": description})
        if owner: data["Owner"] = owner
        if state: data["State"] = state
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("PortfolioItem/Theme", data))

    def get_theme(self, formatted_id: str) -> dict:
        r = self.rally.get("PortfolioItem/Theme", fetch=True, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def update_theme(self, formatted_id: str, **fields) -> dict:
        t = self.rally.get("PortfolioItem/Theme", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": t.ObjectID}
        data.update(self.h.resolve_fields(fields))
        return _serialize(self.rally.update("PortfolioItem/Theme", data))

    def delete_theme(self, formatted_id: str) -> str:
        t = self.rally.get("PortfolioItem/Theme", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("PortfolioItem/Theme", t.ObjectID)
        return f"Deleted {formatted_id}"

    def query_themes(self, query: str = None, order: str = "FormattedID",
                     max_results: int = 200) -> list[dict]:
        kw = {"fetch": True, "order": order}
        if query: kw["query"] = query
        return _to_list(self.rally.get("PortfolioItem/Theme", **kw), max_results)


# ─── TEST AGENT ───────────────────────────────────────────────────────────

class TestAgent(BaseAgent):
    """Handles Test Cases, Test Case Results, Test Sets."""
    name = "TestAgent"

    def create_test_case(self, name: str, work_product: str = None, description: str = None,
                         owner: str = None, method: str = "Manual", test_type: str = "Acceptance",
                         priority: str = "Useful", pre_conditions: str = None,
                         post_conditions: str = None, validation_input: str = None,
                         validation_expected_result: str = None, tags: list[str] = None,
                         custom_fields: dict = None) -> dict:
        data = _clean({"Name": name, "Description": description, "Method": method,
                       "Type": test_type, "Priority": priority, "PreConditions": pre_conditions,
                       "PostConditions": post_conditions, "ValidationInput": validation_input,
                       "ValidationExpectedResult": validation_expected_result})
        if work_product: data["WorkProduct"] = self.h.find_artifact_ref_auto(work_product)
        if owner: data["Owner"] = owner
        if tags:  data["Tags"] = [self.h.find_or_create_tag(t) for t in tags]
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("TestCase", data))

    def get_test_case(self, formatted_id: str) -> dict:
        r = self.rally.get("TestCase", fetch=True, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def update_test_case(self, formatted_id: str, **fields) -> dict:
        tc = self.rally.get("TestCase", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": tc.ObjectID}
        data.update(self.h.resolve_fields(fields))
        return _serialize(self.rally.update("TestCase", data))

    def delete_test_case(self, formatted_id: str) -> str:
        tc = self.rally.get("TestCase", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("TestCase", tc.ObjectID)
        return f"Deleted {formatted_id}"

    def query_test_cases(self, query: str = None, method: str = None, owner: str = None,
                         order: str = "FormattedID", max_results: int = 200) -> list[dict]:
        conds = []
        if query:  conds.append(query)
        if method: conds.append(f'Method = "{method}"')
        if owner:  conds.append(f'Owner.Name = "{owner}"')
        kw = {"fetch": True, "order": order}
        if conds: kw["query"] = conds
        return _to_list(self.rally.get("TestCase", **kw), max_results)

    def add_test_case_result(self, test_case_id: str, verdict: str, build: str = None,
                             date: str = None, notes: str = None, duration: float = None,
                             tester: str = None, custom_fields: dict = None) -> dict:
        tc_ref = self.h.find_artifact_ref("TestCase", test_case_id)
        data = _clean({"TestCase": tc_ref, "Verdict": verdict, "Build": build,
                       "Date": date or datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "Notes": notes, "Duration": duration})
        if tester: data["Tester"] = tester
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("TestCaseResult", data))

    def query_test_case_results(self, test_case_id: str = None, verdict: str = None,
                                order: str = "Date DESC", max_results: int = 200) -> list[dict]:
        conds = []
        if test_case_id: conds.append(f'TestCase.FormattedID = "{test_case_id}"')
        if verdict:      conds.append(f'Verdict = "{verdict}"')
        kw = {"fetch": True, "order": order}
        if conds: kw["query"] = conds
        return _to_list(self.rally.get("TestCaseResult", **kw), max_results)

    def create_test_set(self, name: str, iteration: str = None, owner: str = None,
                        description: str = None, custom_fields: dict = None) -> dict:
        data = _clean({"Name": name, "Description": description})
        if iteration: data["Iteration"] = self.h.find_iteration_ref(iteration)
        if owner:     data["Owner"] = owner
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("TestSet", data))

    def get_test_set(self, formatted_id: str) -> dict:
        r = self.rally.get("TestSet", fetch=True, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def query_test_sets(self, query: str = None, order: str = "FormattedID",
                        max_results: int = 200) -> list[dict]:
        kw = {"fetch": True, "order": order}
        if query: kw["query"] = query
        return _to_list(self.rally.get("TestSet", **kw), max_results)


# ─── PLANNING AGENT ───────────────────────────────────────────────────────

class PlanningAgent(BaseAgent):
    """Handles Iterations, Releases, assignments, state transitions."""
    name = "PlanningAgent"

    def create_iteration(self, name: str, start_date: str, end_date: str,
                         state: str = "Planning", project: str = None,
                         notes: str = None, planned_velocity: float = None) -> dict:
        data = _clean({"Name": name, "StartDate": start_date, "EndDate": end_date,
                       "State": state, "Notes": notes, "PlannedVelocity": planned_velocity})
        if project: data["Project"] = self.h.find_project_ref(project)
        return _serialize(self.rally.create("Iteration", data))

    def get_iteration(self, name: str) -> dict:
        r = self.rally.get("Iteration", fetch=True, query=f'Name = "{name}"')
        return _serialize(r.next())

    def update_iteration(self, name: str, **fields) -> dict:
        i = self.rally.get("Iteration", fetch="ObjectID", query=f'Name = "{name}"').next()
        data = {"ObjectID": i.ObjectID}
        data.update(fields)
        return _serialize(self.rally.update("Iteration", data))

    def query_iterations(self, query: str = None, state: str = None, project: str = None,
                         order: str = "StartDate DESC", max_results: int = 50) -> list[dict]:
        conds = []
        if query: conds.append(query)
        if state: conds.append(f'State = "{state}"')
        kw = {"fetch": True, "order": order}
        if conds:   kw["query"] = conds
        if project: kw["project"] = project
        return _to_list(self.rally.get("Iteration", **kw), max_results)

    def get_current_iteration(self) -> dict:
        today = datetime.utcnow().strftime("%Y-%m-%d")
        r = self.rally.get("Iteration", fetch=True,
                           query=[f'StartDate <= "{today}"', f'EndDate >= "{today}"'],
                           order="StartDate DESC")
        return _serialize(r.next())

    def get_iteration_stories(self, iteration_name: str) -> list[dict]:
        r = self.rally.get("UserStory", fetch=True, query=f'Iteration.Name = "{iteration_name}"')
        return _to_list(r)

    def create_release(self, name: str, start_date: str, release_date: str,
                       state: str = "Planning", project: str = None,
                       notes: str = None, planned_velocity: float = None) -> dict:
        data = _clean({"Name": name, "ReleaseStartDate": start_date, "ReleaseDate": release_date,
                       "State": state, "Notes": notes, "PlannedVelocity": planned_velocity})
        if project: data["Project"] = self.h.find_project_ref(project)
        return _serialize(self.rally.create("Release", data))

    def get_release(self, name: str) -> dict:
        r = self.rally.get("Release", fetch=True, query=f'Name = "{name}"')
        return _serialize(r.next())

    def update_release(self, name: str, **fields) -> dict:
        rel = self.rally.get("Release", fetch="ObjectID", query=f'Name = "{name}"').next()
        data = {"ObjectID": rel.ObjectID}
        data.update(fields)
        return _serialize(self.rally.update("Release", data))

    def query_releases(self, query: str = None, state: str = None,
                       order: str = "ReleaseDate DESC", max_results: int = 50) -> list[dict]:
        conds = []
        if query: conds.append(query)
        if state: conds.append(f'State = "{state}"')
        kw = {"fetch": True, "order": order}
        if conds: kw["query"] = conds
        return _to_list(self.rally.get("Release", **kw), max_results)

    def assign_to_iteration(self, formatted_id: str, iteration_name: str) -> dict:
        t = self.h.infer_type(formatted_id)
        a = self.rally.get(t, fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": a.ObjectID, "Iteration": self.h.find_iteration_ref(iteration_name)}
        return _serialize(self.rally.update(t, data))

    def assign_to_release(self, formatted_id: str, release_name: str) -> dict:
        t = self.h.infer_type(formatted_id)
        a = self.rally.get(t, fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": a.ObjectID, "Release": self.h.find_release_ref(release_name)}
        return _serialize(self.rally.update(t, data))

    def assign_owner(self, formatted_id: str, owner_name_or_email: str) -> dict:
        t = self.h.infer_type(formatted_id)
        a = self.rally.get(t, fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        data = {"ObjectID": a.ObjectID, "Owner": owner_name_or_email}
        return _serialize(self.rally.update(t, data))

    def move_story_to_state(self, formatted_id: str, schedule_state: str) -> dict:
        a = self.rally.get("UserStory", fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        return _serialize(self.rally.update("UserStory", {"ObjectID": a.ObjectID, "ScheduleState": schedule_state}))

    def block_artifact(self, formatted_id: str, reason: str) -> dict:
        t = self.h.infer_type(formatted_id)
        a = self.rally.get(t, fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        return _serialize(self.rally.update(t, {"ObjectID": a.ObjectID, "Blocked": True, "BlockedReason": reason}))

    def unblock_artifact(self, formatted_id: str) -> dict:
        t = self.h.infer_type(formatted_id)
        a = self.rally.get(t, fetch="ObjectID", query=f'FormattedID = "{formatted_id}"').next()
        return _serialize(self.rally.update(t, {"ObjectID": a.ObjectID, "Blocked": False, "BlockedReason": ""}))


# ─── COLLABORATION AGENT ──────────────────────────────────────────────────

class CollaborationAgent(BaseAgent):
    """Handles Attachments, Tags, Discussions, Users, Workspace/Project context."""
    name = "CollaborationAgent"

    # ── Attachments ──
    def add_attachment(self, artifact_id: str, file_path: str, content_type: str = None) -> str:
        artifact = self.h.get_artifact_object(artifact_id)
        ct = content_type or self.h.guess_content_type(file_path)
        self.rally.addAttachment(artifact, file_path, ct)
        return f"Attached {os.path.basename(file_path)} to {artifact_id}"

    def get_attachments(self, artifact_id: str) -> list[dict]:
        artifact = self.h.get_artifact_object(artifact_id)
        atts = self.rally.getAttachments(artifact)
        return [{"Name": getattr(a, "Name", None), "Size": getattr(a, "Size", None),
                 "ContentType": getattr(a, "ContentType", None)} for a in atts]

    def download_attachment(self, artifact_id: str, filename: str, save_path: str) -> str:
        artifact = self.h.get_artifact_object(artifact_id)
        att = self.rally.getAttachment(artifact, filename)
        content = att.Content
        if isinstance(content, str): content = content.encode("utf-8")
        with open(save_path, "wb") as f: f.write(content)
        return f"Downloaded {filename} to {save_path}"

    # ── Tags ──
    def create_tag(self, name: str) -> dict:
        return _serialize(self.rally.create("Tag", {"Name": name}))

    def query_tags(self, name_contains: str = None, max_results: int = 100) -> list[dict]:
        kw = {"fetch": True}
        if name_contains: kw["query"] = f'Name contains "{name_contains}"'
        return _to_list(self.rally.get("Tag", **kw), max_results)

    def add_tags_to_artifact(self, artifact_id: str, tag_names: list[str]) -> dict:
        t = self.h.infer_type(artifact_id)
        a = self.rally.get(t, fetch="ObjectID,Tags", query=f'FormattedID = "{artifact_id}"').next()
        existing = []
        try:
            for tag in a.Tags: existing.append(tag.ref)
        except Exception: pass
        new_refs = [self.h.find_or_create_tag(n) for n in tag_names]
        all_tags = existing + [r for r in new_refs if r not in existing]
        return _serialize(self.rally.update(t, {"ObjectID": a.ObjectID, "Tags": all_tags}))

    def remove_tags_from_artifact(self, artifact_id: str, tag_names: list[str]) -> dict:
        t = self.h.infer_type(artifact_id)
        a = self.rally.get(t, fetch="ObjectID,Tags", query=f'FormattedID = "{artifact_id}"').next()
        remove_set = {n.lower() for n in tag_names}
        keep = []
        try:
            for tag in a.Tags:
                if tag.Name.lower() not in remove_set: keep.append(tag.ref)
        except Exception: pass
        return _serialize(self.rally.update(t, {"ObjectID": a.ObjectID, "Tags": keep}))

    # ── Discussions ──
    def add_discussion_post(self, artifact_id: str, text: str) -> dict:
        t = self.h.infer_type(artifact_id)
        a = self.rally.get(t, fetch="ObjectID", query=f'FormattedID = "{artifact_id}"').next()
        return _serialize(self.rally.create("ConversationPost", {"Artifact": a.ref, "Text": text}))

    def get_discussion_posts(self, artifact_id: str, max_results: int = 50) -> list[dict]:
        r = self.rally.get("ConversationPost", fetch=True,
                           query=f'Artifact.FormattedID = "{artifact_id}"', order="CreationDate DESC")
        return _to_list(r, max_results)

    # ── Users ──
    def get_current_user(self) -> dict:
        u = self.rally.getUserInfo()
        return _serialize(u[0]) if isinstance(u, list) and u else _serialize(u)

    def get_user_by_name(self, name: str) -> dict:
        r = self.rally.get("User", fetch=True, query=f'DisplayName = "{name}"')
        return _serialize(r.next())

    def get_user_by_email(self, email: str) -> dict:
        r = self.rally.get("User", fetch=True, query=f'EmailAddress = "{email}"')
        return _serialize(r.next())

    def query_users(self, query: str = None, max_results: int = 200) -> list[dict]:
        kw = {"fetch": "DisplayName,EmailAddress,ObjectID,Disabled"}
        if query: kw["query"] = query
        return _to_list(self.rally.get("User", **kw), max_results)

    def get_team_members(self, project_name: str = None) -> list[dict]:
        kw = {"fetch": "DisplayName,EmailAddress,ObjectID"}
        if project_name: kw["project"] = project_name
        return _to_list(self.rally.get("User", **kw))

    # ── Context ──
    def get_workspace(self) -> dict:
        return _serialize(self.rally.getWorkspace())

    def get_workspaces(self) -> list[dict]:
        return [_serialize(w) for w in self.rally.getWorkspaces()]

    def get_project(self, name: str = None) -> dict:
        return _serialize(self.rally.getProject(name=name) if name else self.rally.getProject())

    def get_projects(self, workspace: str = None) -> list[dict]:
        kw = {"fetch": "Name,ObjectID,State,Owner"}
        if workspace: kw["workspace"] = workspace
        return _to_list(self.rally.get("Project", **kw))

    def switch_workspace(self, workspace_name: str) -> str:
        self.rally.setWorkspace(workspace_name)
        return f"Switched to workspace: {workspace_name}"

    def switch_project(self, project_name: str) -> str:
        self.rally.setProject(project_name)
        return f"Switched to project: {project_name}"


# ─── REPORTING AGENT ──────────────────────────────────────────────────────

class ReportingAgent(BaseAgent):
    """Handles reporting, search, schema introspection, bulk ops."""
    name = "ReportingAgent"

    def get_iteration_burndown_data(self, iteration_name: str) -> dict:
        stories = _to_list(self.rally.get(
            "UserStory", fetch="FormattedID,Name,PlanEstimate,ScheduleState",
            query=f'Iteration.Name = "{iteration_name}"'))
        total = sum(s.get("PlanEstimate", 0) or 0 for s in stories)
        state_counts, state_points = {}, {}
        for s in stories:
            st = s.get("ScheduleState", "Unknown")
            state_counts[st] = state_counts.get(st, 0) + 1
            state_points[st] = state_points.get(st, 0) + (s.get("PlanEstimate", 0) or 0)
        return {"iteration": iteration_name, "total_stories": len(stories),
                "total_points": total, "state_counts": state_counts, "state_points": state_points}

    def get_velocity_data(self, num_iterations: int = 5) -> list[dict]:
        iters = _to_list(self.rally.get("Iteration", fetch=True, order="EndDate DESC"), num_iterations)
        results = []
        for itr in iters:
            name = itr.get("Name", "")
            stories = _to_list(self.rally.get(
                "UserStory", fetch="PlanEstimate,ScheduleState",
                query=f'Iteration.Name = "{name}"'))
            total = sum(s.get("PlanEstimate", 0) or 0 for s in stories)
            accepted = sum((s.get("PlanEstimate", 0) or 0) for s in stories if s.get("ScheduleState") == "Accepted")
            results.append({"iteration": name, "committed": total, "accepted": accepted, "count": len(stories)})
        return results

    def get_revision_history(self, artifact_id: str, max_results: int = 20) -> list[dict]:
        t = self.h.infer_type(artifact_id)
        a = self.rally.get(t, fetch="RevisionHistory", query=f'FormattedID = "{artifact_id}"').next()
        try:
            rh = a.RevisionHistory
            r = self.rally.get("Revision", fetch=True,
                               query=f'RevisionHistory.ObjectID = "{rh.oid}"', order="RevisionNumber DESC")
            return _to_list(r, max_results)
        except Exception as e:
            logger.warning("Revision fetch failed for %s: %s", artifact_id, e)
            return []

    def search_artifacts(self, search_text: str, artifact_types: list[str] = None,
                         max_results: int = 50) -> list[dict]:
        if not artifact_types:
            artifact_types = ["UserStory", "Defect", "Task", "PortfolioItem/Feature", "TestCase"]
        results = []
        for t in artifact_types:
            try:
                r = self.rally.get(t, fetch="FormattedID,Name,ScheduleState,Owner,Project",
                                   query=f'Name contains "{search_text}"')
                for item in r:
                    if len(results) >= max_results: break
                    d = _serialize(item)
                    d["_type"] = t
                    results.append(d)
            except Exception: pass
        return results

    def get_artifact(self, formatted_id: str) -> dict:
        t = self.h.infer_type(formatted_id)
        r = self.rally.get(t, fetch=True, query=f'FormattedID = "{formatted_id}"')
        return _serialize(r.next())

    def get_allowed_values(self, entity_type: str, field_name: str) -> list[str]:
        return [str(v) for v in self.rally.getAllowedValues(entity_type, field_name)]

    def get_entity_type_info(self, entity_type: str) -> dict:
        return _serialize(self.rally.typedef(entity_type))

    def bulk_create_user_stories(self, stories: list[dict]) -> list[dict]:
        results = []
        for s in stories:
            name = s.pop("name")
            data = _clean({"Name": name})
            data.update(s)
            results.append(_serialize(self.rally.create("UserStory", data)))
        return results

    def bulk_update_artifacts(self, updates: list[dict]) -> list[dict]:
        results = []
        for u in updates:
            fid = u.pop("formatted_id")
            t = self.h.infer_type(fid)
            a = self.rally.get(t, fetch="ObjectID", query=f'FormattedID = "{fid}"').next()
            data = {"ObjectID": a.ObjectID}
            data.update(self.h.resolve_fields(u))
            results.append(_serialize(self.rally.update(t, data)))
        return results

    def create_defect_suite(self, name: str, description: str = None, owner: str = None,
                            iteration: str = None, schedule_state: str = "Defined",
                            custom_fields: dict = None) -> dict:
        data = _clean({"Name": name, "Description": description, "ScheduleState": schedule_state})
        if owner:     data["Owner"] = owner
        if iteration: data["Iteration"] = self.h.find_iteration_ref(iteration)
        if custom_fields: data.update(custom_fields)
        return _serialize(self.rally.create("DefectSuite", data))

    def query_milestones(self, query: str = None, max_results: int = 50) -> list[dict]:
        kw = {"fetch": True}
        if query: kw["query"] = query
        return _to_list(self.rally.get("Milestone", **kw), max_results)

    def query_changesets(self, artifact_id: str = None, max_results: int = 50) -> list[dict]:
        kw = {"fetch": True}
        if artifact_id: kw["query"] = f'Artifacts.FormattedID = "{artifact_id}"'
        return _to_list(self.rally.get("Changeset", **kw), max_results)


# ═══════════════════════════════════════════════════════════════════════════
# PART 6 — ORCHESTRATOR (Routes queries → sub-agents, parallelizes)
# ═══════════════════════════════════════════════════════════════════════════

AGENT_CLASSES = {
    "StoryAgent":         StoryAgent,
    "DefectAgent":        DefectAgent,
    "TaskAgent":          TaskAgent,
    "PortfolioAgent":     PortfolioAgent,
    "TestAgent":          TestAgent,
    "PlanningAgent":      PlanningAgent,
    "CollaborationAgent": CollaborationAgent,
    "ReportingAgent":     ReportingAgent,
}


class RallyOrchestrator:
    """
    Lightweight orchestrator that routes user queries to domain sub-agents.

    Key design:
      • The orchestrator holds ZERO Rally tool definitions in its context
      • It uses the ToolRegistry for routing decisions only (~3 KB metadata)
      • Sub-agents execute in isolation with their own tool sets
      • Independent queries are parallelized via asyncio + ThreadPoolExecutor

    Usage with Google ADK:
        orchestrator = create_rally_orchestrator(api_key="_key")
        # The orchestrator exposes 3 tools to the LLM:
        #   1. search_tools(query) — find relevant capabilities
        #   2. execute_tool(agent, tool, params) — run a specific tool
        #   3. execute_parallel(tasks) — run multiple tools concurrently
    """

    def __init__(self, conn: RallyConnection):
        self.conn = conn
        self.registry = build_registry()
        self._agents: dict[str, BaseAgent] = {}
        self._executor = ThreadPoolExecutor(max_workers=8)

    def _get_agent(self, name: str) -> BaseAgent:
        """Lazy-initialize and cache sub-agents."""
        if name not in self._agents:
            cls = AGENT_CLASSES.get(name)
            if not cls:
                raise ValueError(f"Unknown agent: {name}")
            self._agents[name] = cls(self.conn)
        return self._agents[name]

    # ── Tool 1: Search (for routing) ──

    def search_tools(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Search the tool registry to find relevant Rally capabilities.

        This is the ONLY tool the orchestrator LLM needs for routing.
        Returns metadata — not implementations.

        Args:
            query: Natural language description of what the user wants.
            top_k: Max results.

        Returns:
            List of tool metadata dicts with agent, name, description.
        """
        matches = self.registry.search(query, top_k)
        return [{"agent": m.agent, "tool": m.name, "description": m.description,
                 "parameters": m.parameters} for m in matches]

    # ── Tool 2: Execute single tool ──

    def execute_tool(self, agent_name: str, tool_name: str, params: dict = None) -> Any:
        """
        Execute a specific tool on a specific sub-agent.

        Args:
            agent_name: Sub-agent name (e.g. "StoryAgent").
            tool_name: Tool/method name (e.g. "create_user_story").
            params: Dict of parameters to pass.

        Returns:
            Tool result (dict, list, or str).
        """
        agent = self._get_agent(agent_name)
        method = getattr(agent, tool_name, None)
        if not method:
            raise ValueError(f"Tool '{tool_name}' not found on {agent_name}")
        return method(**(params or {}))

    # ── Tool 3: Parallel execution ──

    async def execute_parallel(self, tasks: list[dict]) -> list[dict]:
        """
        Execute multiple independent tools concurrently.

        This is the KEY to performance.  When the user asks:
        "Show blocked stories AND open critical defects in Sprint 10"
        → StoryAgent and DefectAgent run SIMULTANEOUSLY.

        Args:
            tasks: List of dicts, each with:
                - agent: str (sub-agent name)
                - tool: str (tool/method name)
                - params: dict (optional parameters)
                - label: str (optional label for result identification)

        Returns:
            List of result dicts: [{"label": "...", "result": ..., "error": None}]
        """
        loop = asyncio.get_event_loop()

        async def _run_one(task: dict) -> dict:
            label = task.get("label", task["tool"])
            try:
                result = await loop.run_in_executor(
                    self._executor,
                    lambda: self.execute_tool(task["agent"], task["tool"],
                                              task.get("params", {}))
                )
                return {"label": label, "result": result, "error": None}
            except Exception as e:
                return {"label": label, "result": None, "error": str(e)}

        return await asyncio.gather(*[_run_one(t) for t in tasks])

    def execute_parallel_sync(self, tasks: list[dict]) -> list[dict]:
        """
        Synchronous wrapper for execute_parallel.

        Use this if your framework doesn't support async natively.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Already in an async context — use thread pool directly
            import concurrent.futures
            results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                futures = {
                    pool.submit(self.execute_tool, t["agent"], t["tool"],
                                t.get("params", {})): t
                    for t in tasks
                }
                for f in concurrent.futures.as_completed(futures):
                    task = futures[f]
                    label = task.get("label", task["tool"])
                    try:
                        results.append({"label": label, "result": f.result(), "error": None})
                    except Exception as e:
                        results.append({"label": label, "result": None, "error": str(e)})
            return results
        else:
            return asyncio.run(self.execute_parallel(tasks))

    # ── Introspection ──

    def list_agents(self) -> list[dict]:
        """List all available sub-agents and their capabilities."""
        return self.registry.list_agents()

    def get_agent_tools(self, agent_name: str) -> list[dict]:
        """Get all tools for a specific sub-agent."""
        entries = self.registry.get_tools_for_agent(agent_name)
        return [{"name": e.name, "description": e.description,
                 "parameters": e.parameters} for e in entries]


# ═══════════════════════════════════════════════════════════════════════════
# PART 7 — GOOGLE ADK INTEGRATION
# ═══════════════════════════════════════════════════════════════════════════

def get_orchestrator_adk_tools() -> list[dict]:
    """
    Returns the 3 orchestrator-level tools for Google ADK registration.

    These are the ONLY tools the LLM sees.  All Rally-specific operations
    are discovered via search_tools and executed via execute_tool or
    execute_parallel.

    Context cost:
      • v1 approach: ~50 KB (all 97 tool definitions loaded)
      • v2 approach: ~2 KB (3 orchestrator tools)
      → 96% context reduction
    """
    return [
        {
            "name": "search_rally_tools",
            "description": (
                "Search for Rally capabilities by describing what you want to do. "
                "Returns matching tool names, their sub-agent, and parameters. "
                "Use this FIRST to find the right tool before executing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language description (e.g., 'create a user story', 'find open defects')"
                    },
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
        {
            "name": "execute_rally_tool",
            "description": (
                "Execute a specific Rally tool on a sub-agent. "
                "Use search_rally_tools first to find the right agent and tool name."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_name": {
                        "type": "string",
                        "description": "Sub-agent name (e.g., StoryAgent, DefectAgent)",
                        "enum": list(AGENT_CLASSES.keys()),
                    },
                    "tool_name": {
                        "type": "string",
                        "description": "Tool method name (e.g., create_user_story)",
                    },
                    "params": {
                        "type": "object",
                        "description": "Parameters to pass to the tool",
                    },
                },
                "required": ["agent_name", "tool_name"],
            },
        },
        {
            "name": "execute_rally_parallel",
            "description": (
                "Execute multiple Rally tools concurrently for maximum speed. "
                "Use when a query involves independent operations across different domains. "
                "Example: 'Show blocked stories AND open defects' → 2 parallel queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "agent": {"type": "string", "description": "Sub-agent name"},
                                "tool": {"type": "string", "description": "Tool method name"},
                                "params": {"type": "object", "description": "Tool parameters"},
                                "label": {"type": "string", "description": "Label for identifying results"},
                            },
                            "required": ["agent", "tool"],
                        },
                        "description": "List of independent tasks to run concurrently",
                    },
                },
                "required": ["tasks"],
            },
        },
    ]


# ═══════════════════════════════════════════════════════════════════════════
# PART 8 — FACTORY FUNCTION
# ═══════════════════════════════════════════════════════════════════════════

def create_rally_orchestrator(
    server: str = "rally1.rallydev.com",
    api_key: str = None,
    username: str = None,
    password: str = None,
    workspace: str = None,
    project: str = None,
) -> RallyOrchestrator:
    """
    Create a fully configured Rally orchestrator.

    This is the main entry point for the v2 architecture.

    Args:
        server: Rally server hostname.
        api_key: Rally API key (recommended).
        username: Rally username (fallback).
        password: Rally password (fallback).
        workspace: Default workspace name.
        project: Default project name.

    Returns:
        RallyOrchestrator ready for use with Google ADK.

    Example:
        from rally_tools_v2 import create_rally_orchestrator, get_orchestrator_adk_tools

        # Create orchestrator
        orch = create_rally_orchestrator(api_key="_key", workspace="WS", project="Proj")

        # Register with Google ADK
        from google.adk import Agent
        agent = Agent(
            tools=get_orchestrator_adk_tools(),
            tool_handlers={
                "search_rally_tools": orch.search_tools,
                "execute_rally_tool": orch.execute_tool,
                "execute_rally_parallel": orch.execute_parallel_sync,
            }
        )
    """
    conn = RallyConnection.get_or_create(
        server=server, api_key=api_key, username=username,
        password=password, workspace=workspace, project=project,
    )
    return RallyOrchestrator(conn)
