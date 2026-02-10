"""
Rally Project Management - Comprehensive AI Agent Tools
========================================================
A complete set of tool functions wrapping the pyral SDK for use with
Google ADK (Agent Development Kit) or any AI agent framework.

Requirements:
    pip install pyral

Usage:
    from rally_tools import RallyTools
    rt = RallyTools(server="rally1.rallydev.com", api_key="_your_api_key",
                    workspace="Your Workspace", project="Your Project")

    # Example: Create a user story
    story = rt.create_user_story(name="My Story", description="Details here")
"""

from __future__ import annotations
import os
import json
import base64
import logging
from typing import Any, Optional, Union
from datetime import datetime

from pyral import Rally
from pyral.entity import RallyRESTResponse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _serialize_rally_object(obj: Any) -> dict:
    """Convert a pyral entity object into a plain dictionary."""
    if obj is None:
        return None
    if isinstance(obj, str):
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
                result[attr] = [_serialize_rally_object(v) for v in val[:20]]
            else:
                result[attr] = str(val)
        except Exception:
            pass
    return result


def _response_to_list(response: RallyRESTResponse, max_items: int = 200) -> list[dict]:
    """Convert a RallyRESTResponse iterator into a list of dicts."""
    items = []
    for i, item in enumerate(response):
        if i >= max_items:
            break
        items.append(_serialize_rally_object(item))
    return items


def _clean_kwargs(data: dict) -> dict:
    """Remove None values from a dict before sending to Rally."""
    return {k: v for k, v in data.items() if v is not None}


# ---------------------------------------------------------------------------
# Main RallyTools class
# ---------------------------------------------------------------------------

class RallyTools:
    """
    Comprehensive Rally tool functions for AI agent integration.

    Covers all major Rally operations:
      - Connection & context management
      - User Stories (CRUD + query + rank)
      - Defects (CRUD + query)
      - Tasks (CRUD + query)
      - Portfolio Items: Features, Initiatives, Themes (CRUD + query)
      - Test Cases, Test Sets, Test Case Results
      - Iterations & Releases (CRUD + query)
      - Attachments (upload / download / list)
      - Tags (add / remove / list)
      - Users & Permissions (read)
      - Projects & Workspaces (read / switch)
      - Search across artifact types
      - Custom fields support
      - Ranking / reordering
      - Allowed values lookup
    """

    def __init__(
        self,
        server: str = "rally1.rallydev.com",
        api_key: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        workspace: Optional[str] = None,
        project: Optional[str] = None,
        isolated_workspace: bool = False,
    ):
        """
        Initialize connection to Rally.

        Args:
            server: Rally server hostname (default: rally1.rallydev.com).
            api_key: Rally API key (starts with underscore). Preferred auth method.
            username: Rally username (email). Use only if api_key is not available.
            password: Rally password. Use only if api_key is not available.
            workspace: Name of the Rally workspace to connect to.
            project: Name of the Rally project to connect to.
            isolated_workspace: If True, locks to a single workspace for performance.
        """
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
        connect_args["isolated_workspace"] = isolated_workspace

        self.rally = Rally(**connect_args)
        logger.info("Connected to Rally at %s", server)

    # -----------------------------------------------------------------------
    # CONTEXT MANAGEMENT
    # -----------------------------------------------------------------------

    def get_workspace(self) -> dict:
        """Get the current workspace info.

        Returns:
            dict with workspace Name, ref, ObjectID.
        """
        ws = self.rally.getWorkspace()
        return _serialize_rally_object(ws)

    def get_workspaces(self) -> list[dict]:
        """List all workspaces accessible to the authenticated user.

        Returns:
            List of workspace dicts.
        """
        workspaces = self.rally.getWorkspaces()
        return [_serialize_rally_object(w) for w in workspaces]

    def get_project(self, name: Optional[str] = None) -> dict:
        """Get a project by name or the current default project.

        Args:
            name: Project name. If None, returns current default project.

        Returns:
            dict with project info.
        """
        if name:
            proj = self.rally.getProject(name=name)
        else:
            proj = self.rally.getProject()
        return _serialize_rally_object(proj)

    def get_projects(self, workspace: Optional[str] = None) -> list[dict]:
        """List all projects in the current (or specified) workspace.

        Args:
            workspace: Optional workspace name to list projects from.

        Returns:
            List of project dicts.
        """
        kwargs = {}
        if workspace:
            kwargs["workspace"] = workspace
        response = self.rally.get("Project", fetch="Name,ObjectID,State,Owner", **kwargs)
        return _response_to_list(response)

    def switch_workspace(self, workspace_name: str) -> str:
        """Switch the active workspace context.

        Args:
            workspace_name: Name of the workspace to switch to.

        Returns:
            Confirmation message.
        """
        self.rally.setWorkspace(workspace_name)
        return f"Switched to workspace: {workspace_name}"

    def switch_project(self, project_name: str) -> str:
        """Switch the active project context.

        Args:
            project_name: Name of the project to switch to.

        Returns:
            Confirmation message.
        """
        self.rally.setProject(project_name)
        return f"Switched to project: {project_name}"

    # -----------------------------------------------------------------------
    # USER STORIES (HierarchicalRequirement)
    # -----------------------------------------------------------------------

    def create_user_story(
        self,
        name: str,
        description: Optional[str] = None,
        owner: Optional[str] = None,
        schedule_state: str = "Defined",
        plan_estimate: Optional[float] = None,
        iteration: Optional[str] = None,
        release: Optional[str] = None,
        project: Optional[str] = None,
        parent: Optional[str] = None,
        portfolio_item: Optional[str] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
        blocked: bool = False,
        blocked_reason: Optional[str] = None,
        ready: bool = False,
        custom_fields: Optional[dict] = None,
    ) -> dict:
        """
        Create a new User Story in Rally.

        Args:
            name: Story title (required).
            description: HTML description of the story.
            owner: Owner's email or display name.
            schedule_state: One of Defined, In-Progress, Completed, Accepted.
            plan_estimate: Story points estimate.
            iteration: Iteration name to assign the story to.
            release: Release name to assign the story to.
            project: Project name (defaults to current project).
            parent: FormattedID of parent story (e.g., "US100").
            portfolio_item: FormattedID of parent feature (e.g., "F200").
            tags: List of tag names to apply.
            notes: Additional notes (HTML).
            blocked: Whether the story is blocked.
            blocked_reason: Reason for being blocked.
            ready: Whether the story is ready for development.
            custom_fields: Dict of custom field name->value (use c_ prefix).

        Returns:
            dict of the created story with all fields.
        """
        data = _clean_kwargs({
            "Name": name,
            "Description": description,
            "ScheduleState": schedule_state,
            "PlanEstimate": plan_estimate,
            "Notes": notes,
            "Blocked": blocked,
            "BlockedReason": blocked_reason,
            "Ready": ready,
        })
        if owner:
            data["Owner"] = owner
        if iteration:
            data["Iteration"] = self._find_iteration_ref(iteration)
        if release:
            data["Release"] = self._find_release_ref(release)
        if project:
            data["Project"] = self._find_project_ref(project)
        if parent:
            data["Parent"] = self._find_artifact_ref("HierarchicalRequirement", parent)
        if portfolio_item:
            data["PortfolioItem"] = self._find_artifact_ref("PortfolioItem/Feature", portfolio_item)
        if tags:
            data["Tags"] = [self._find_or_create_tag(t) for t in tags]
        if custom_fields:
            data.update(custom_fields)

        result = self.rally.create("UserStory", data)
        return _serialize_rally_object(result)

    def get_user_story(self, formatted_id: str, fetch_fields: Optional[list[str]] = None) -> dict:
        """
        Get a single User Story by its FormattedID.

        Args:
            formatted_id: The story ID, e.g. "US123".
            fetch_fields: Specific fields to fetch. None = all fields.

        Returns:
            dict of the story.
        """
        fetch = True if not fetch_fields else ",".join(fetch_fields)
        response = self.rally.get("UserStory", fetch=fetch,
                                  query=f'FormattedID = "{formatted_id}"')
        item = response.next()
        return _serialize_rally_object(item)

    def update_user_story(self, formatted_id: str, **fields) -> dict:
        """
        Update an existing User Story.

        Args:
            formatted_id: The story ID, e.g. "US123".
            **fields: Any story fields to update. Common fields:
                Name, Description, ScheduleState, PlanEstimate,
                Owner, Blocked, BlockedReason, Notes, Ready,
                Iteration (name), Release (name), c_CustomField, etc.

        Returns:
            dict of the updated story.
        """
        story = self.rally.get("UserStory", fetch="ObjectID",
                               query=f'FormattedID = "{formatted_id}"').next()
        update_data = {"ObjectID": story.ObjectID}
        update_data.update(self._resolve_fields(fields))
        result = self.rally.update("UserStory", update_data)
        return _serialize_rally_object(result)

    def delete_user_story(self, formatted_id: str) -> str:
        """
        Delete a User Story by FormattedID.

        Args:
            formatted_id: The story ID, e.g. "US123".

        Returns:
            Confirmation message.
        """
        story = self.rally.get("UserStory", fetch="ObjectID",
                               query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("UserStory", story.ObjectID)
        return f"Deleted UserStory {formatted_id}"

    def query_user_stories(
        self,
        query: Optional[str] = None,
        schedule_state: Optional[str] = None,
        iteration: Optional[str] = None,
        release: Optional[str] = None,
        owner: Optional[str] = None,
        project: Optional[str] = None,
        tags: Optional[list[str]] = None,
        order: str = "FormattedID",
        fetch_fields: Optional[list[str]] = None,
        max_results: int = 200,
    ) -> list[dict]:
        """
        Query User Stories with filters.

        Args:
            query: Raw Rally query string (e.g., 'PlanEstimate > 5').
            schedule_state: Filter by state (Defined, In-Progress, etc.).
            iteration: Filter by iteration name.
            release: Filter by release name.
            owner: Filter by owner name/email.
            project: Filter by project name.
            tags: Filter by tag names (stories must have ALL listed tags).
            order: Sort order (e.g., "Rank ASC", "FormattedID DESC").
            fetch_fields: Fields to return. None = common fields.
            max_results: Maximum number of results to return.

        Returns:
            List of story dicts.
        """
        conditions = []
        if query:
            conditions.append(query)
        if schedule_state:
            conditions.append(f'ScheduleState = "{schedule_state}"')
        if iteration:
            conditions.append(f'Iteration.Name = "{iteration}"')
        if release:
            conditions.append(f'Release.Name = "{release}"')
        if owner:
            conditions.append(f'Owner.Name = "{owner}"')
        if tags:
            for tag in tags:
                conditions.append(f'Tags.Name = "{tag}"')

        fetch = True if not fetch_fields else ",".join(fetch_fields)
        kwargs = {"fetch": fetch, "order": order}
        if conditions:
            kwargs["query"] = conditions
        if project:
            kwargs["project"] = project

        response = self.rally.get("UserStory", **kwargs)
        return _response_to_list(response, max_results)

    def get_user_story_children(self, formatted_id: str) -> list[dict]:
        """Get all child stories of a parent story.

        Args:
            formatted_id: Parent story ID (e.g., "US100").

        Returns:
            List of child story dicts.
        """
        return self.query_user_stories(query=f'Parent.FormattedID = "{formatted_id}"')

    def get_user_story_tasks(self, formatted_id: str) -> list[dict]:
        """Get all tasks associated with a user story.

        Args:
            formatted_id: Story ID (e.g., "US123").

        Returns:
            List of task dicts.
        """
        return self.query_tasks(query=f'WorkProduct.FormattedID = "{formatted_id}"')

    # -----------------------------------------------------------------------
    # DEFECTS
    # -----------------------------------------------------------------------

    def create_defect(
        self,
        name: str,
        description: Optional[str] = None,
        owner: Optional[str] = None,
        state: str = "Submitted",
        severity: str = "Major Problem",
        priority: str = "Normal",
        schedule_state: str = "Defined",
        iteration: Optional[str] = None,
        release: Optional[str] = None,
        project: Optional[str] = None,
        found_in_build: Optional[str] = None,
        environment: Optional[str] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
        custom_fields: Optional[dict] = None,
    ) -> dict:
        """
        Create a new Defect in Rally.

        Args:
            name: Defect title (required).
            description: HTML description.
            owner: Owner's email or display name.
            state: Defect state (Submitted, Open, Fixed, Closed, etc.).
            severity: Severity level (Cosmetic, Minor Problem, Major Problem, Crash/Data Loss).
            priority: Priority (None, Low, Normal, High).
            schedule_state: Schedule state (Defined, In-Progress, Completed, Accepted).
            iteration: Iteration name.
            release: Release name.
            project: Project name.
            found_in_build: Build where defect was found.
            environment: Environment info.
            tags: List of tag names.
            notes: Additional notes.
            custom_fields: Dict of custom fields (use c_ prefix).

        Returns:
            dict of the created defect.
        """
        data = _clean_kwargs({
            "Name": name,
            "Description": description,
            "State": state,
            "Severity": severity,
            "Priority": priority,
            "ScheduleState": schedule_state,
            "FoundInBuild": found_in_build,
            "Environment": environment,
            "Notes": notes,
        })
        if owner:
            data["Owner"] = owner
        if iteration:
            data["Iteration"] = self._find_iteration_ref(iteration)
        if release:
            data["Release"] = self._find_release_ref(release)
        if project:
            data["Project"] = self._find_project_ref(project)
        if tags:
            data["Tags"] = [self._find_or_create_tag(t) for t in tags]
        if custom_fields:
            data.update(custom_fields)

        result = self.rally.create("Defect", data)
        return _serialize_rally_object(result)

    def get_defect(self, formatted_id: str, fetch_fields: Optional[list[str]] = None) -> dict:
        """Get a single Defect by FormattedID.

        Args:
            formatted_id: e.g. "DE456".
            fetch_fields: Specific fields to fetch.

        Returns:
            dict of the defect.
        """
        fetch = True if not fetch_fields else ",".join(fetch_fields)
        response = self.rally.get("Defect", fetch=fetch,
                                  query=f'FormattedID = "{formatted_id}"')
        return _serialize_rally_object(response.next())

    def update_defect(self, formatted_id: str, **fields) -> dict:
        """Update an existing Defect.

        Args:
            formatted_id: e.g. "DE456".
            **fields: Fields to update (Name, State, Severity, Priority,
                      ScheduleState, Owner, etc.).

        Returns:
            dict of the updated defect.
        """
        defect = self.rally.get("Defect", fetch="ObjectID",
                                query=f'FormattedID = "{formatted_id}"').next()
        update_data = {"ObjectID": defect.ObjectID}
        update_data.update(self._resolve_fields(fields))
        result = self.rally.update("Defect", update_data)
        return _serialize_rally_object(result)

    def delete_defect(self, formatted_id: str) -> str:
        """Delete a Defect by FormattedID.

        Args:
            formatted_id: e.g. "DE456".

        Returns:
            Confirmation message.
        """
        defect = self.rally.get("Defect", fetch="ObjectID",
                                query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("Defect", defect.ObjectID)
        return f"Deleted Defect {formatted_id}"

    def query_defects(
        self,
        query: Optional[str] = None,
        state: Optional[str] = None,
        severity: Optional[str] = None,
        priority: Optional[str] = None,
        schedule_state: Optional[str] = None,
        owner: Optional[str] = None,
        iteration: Optional[str] = None,
        release: Optional[str] = None,
        order: str = "FormattedID",
        fetch_fields: Optional[list[str]] = None,
        max_results: int = 200,
    ) -> list[dict]:
        """
        Query Defects with filters.

        Args:
            query: Raw Rally query string.
            state: Filter by defect state.
            severity: Filter by severity.
            priority: Filter by priority.
            schedule_state: Filter by schedule state.
            owner: Filter by owner.
            iteration: Filter by iteration name.
            release: Filter by release name.
            order: Sort order.
            fetch_fields: Fields to return.
            max_results: Max results.

        Returns:
            List of defect dicts.
        """
        conditions = []
        if query:
            conditions.append(query)
        if state:
            conditions.append(f'State = "{state}"')
        if severity:
            conditions.append(f'Severity = "{severity}"')
        if priority:
            conditions.append(f'Priority = "{priority}"')
        if schedule_state:
            conditions.append(f'ScheduleState = "{schedule_state}"')
        if owner:
            conditions.append(f'Owner.Name = "{owner}"')
        if iteration:
            conditions.append(f'Iteration.Name = "{iteration}"')
        if release:
            conditions.append(f'Release.Name = "{release}"')

        fetch = True if not fetch_fields else ",".join(fetch_fields)
        kwargs = {"fetch": fetch, "order": order}
        if conditions:
            kwargs["query"] = conditions

        response = self.rally.get("Defect", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # TASKS
    # -----------------------------------------------------------------------

    def create_task(
        self,
        name: str,
        work_product: str,
        description: Optional[str] = None,
        owner: Optional[str] = None,
        state: str = "Defined",
        estimate: Optional[float] = None,
        to_do: Optional[float] = None,
        actuals: Optional[float] = None,
        iteration: Optional[str] = None,
        blocked: bool = False,
        blocked_reason: Optional[str] = None,
        custom_fields: Optional[dict] = None,
    ) -> dict:
        """
        Create a new Task in Rally.

        Args:
            name: Task title (required).
            work_product: FormattedID of parent story or defect (e.g., "US123").
            description: Task description.
            owner: Owner email or display name.
            state: Task state (Defined, In-Progress, Completed).
            estimate: Estimated hours.
            to_do: Remaining hours.
            actuals: Actual hours spent.
            iteration: Iteration name.
            blocked: Whether task is blocked.
            blocked_reason: Reason for being blocked.
            custom_fields: Dict of custom fields.

        Returns:
            dict of the created task.
        """
        data = _clean_kwargs({
            "Name": name,
            "State": state,
            "Description": description,
            "Estimate": estimate,
            "ToDo": to_do,
            "Actuals": actuals,
            "Blocked": blocked,
            "BlockedReason": blocked_reason,
        })
        data["WorkProduct"] = self._find_artifact_ref_multi(work_product)
        if owner:
            data["Owner"] = owner
        if iteration:
            data["Iteration"] = self._find_iteration_ref(iteration)
        if custom_fields:
            data.update(custom_fields)

        result = self.rally.create("Task", data)
        return _serialize_rally_object(result)

    def get_task(self, formatted_id: str, fetch_fields: Optional[list[str]] = None) -> dict:
        """Get a single Task by FormattedID.

        Args:
            formatted_id: e.g. "TA789".
            fetch_fields: Specific fields to fetch.

        Returns:
            dict of the task.
        """
        fetch = True if not fetch_fields else ",".join(fetch_fields)
        response = self.rally.get("Task", fetch=fetch,
                                  query=f'FormattedID = "{formatted_id}"')
        return _serialize_rally_object(response.next())

    def update_task(self, formatted_id: str, **fields) -> dict:
        """Update an existing Task.

        Args:
            formatted_id: e.g. "TA789".
            **fields: Fields to update (Name, State, Estimate, ToDo, Actuals,
                      Owner, Blocked, etc.).

        Returns:
            dict of the updated task.
        """
        task = self.rally.get("Task", fetch="ObjectID",
                              query=f'FormattedID = "{formatted_id}"').next()
        update_data = {"ObjectID": task.ObjectID}
        update_data.update(self._resolve_fields(fields))
        result = self.rally.update("Task", update_data)
        return _serialize_rally_object(result)

    def delete_task(self, formatted_id: str) -> str:
        """Delete a Task by FormattedID.

        Args:
            formatted_id: e.g. "TA789".

        Returns:
            Confirmation message.
        """
        task = self.rally.get("Task", fetch="ObjectID",
                              query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("Task", task.ObjectID)
        return f"Deleted Task {formatted_id}"

    def query_tasks(
        self,
        query: Optional[str] = None,
        state: Optional[str] = None,
        owner: Optional[str] = None,
        iteration: Optional[str] = None,
        order: str = "FormattedID",
        fetch_fields: Optional[list[str]] = None,
        max_results: int = 200,
    ) -> list[dict]:
        """
        Query Tasks with filters.

        Args:
            query: Raw Rally query string.
            state: Filter by state (Defined, In-Progress, Completed).
            owner: Filter by owner.
            iteration: Filter by iteration name.
            order: Sort order.
            fetch_fields: Fields to return.
            max_results: Max results.

        Returns:
            List of task dicts.
        """
        conditions = []
        if query:
            conditions.append(query)
        if state:
            conditions.append(f'State = "{state}"')
        if owner:
            conditions.append(f'Owner.Name = "{owner}"')
        if iteration:
            conditions.append(f'Iteration.Name = "{iteration}"')

        fetch = True if not fetch_fields else ",".join(fetch_fields)
        kwargs = {"fetch": fetch, "order": order}
        if conditions:
            kwargs["query"] = conditions

        response = self.rally.get("Task", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # PORTFOLIO ITEMS: FEATURES
    # -----------------------------------------------------------------------

    def create_feature(
        self,
        name: str,
        description: Optional[str] = None,
        owner: Optional[str] = None,
        state: Optional[str] = None,
        parent: Optional[str] = None,
        release: Optional[str] = None,
        project: Optional[str] = None,
        planned_start_date: Optional[str] = None,
        planned_end_date: Optional[str] = None,
        tags: Optional[list[str]] = None,
        notes: Optional[str] = None,
        custom_fields: Optional[dict] = None,
    ) -> dict:
        """
        Create a new Feature (Portfolio Item).

        Args:
            name: Feature title (required).
            description: HTML description.
            owner: Owner email or display name.
            state: Portfolio item state.
            parent: FormattedID of parent Initiative (e.g., "I100").
            release: Release name.
            project: Project name.
            planned_start_date: ISO date string (YYYY-MM-DD).
            planned_end_date: ISO date string (YYYY-MM-DD).
            tags: List of tag names.
            notes: Additional notes.
            custom_fields: Dict of custom fields.

        Returns:
            dict of the created feature.
        """
        data = _clean_kwargs({
            "Name": name,
            "Description": description,
            "Notes": notes,
            "PlannedStartDate": planned_start_date,
            "PlannedEndDate": planned_end_date,
        })
        if owner:
            data["Owner"] = owner
        if state:
            data["State"] = state
        if parent:
            data["Parent"] = self._find_artifact_ref("PortfolioItem/Initiative", parent)
        if release:
            data["Release"] = self._find_release_ref(release)
        if project:
            data["Project"] = self._find_project_ref(project)
        if tags:
            data["Tags"] = [self._find_or_create_tag(t) for t in tags]
        if custom_fields:
            data.update(custom_fields)

        result = self.rally.create("PortfolioItem/Feature", data)
        return _serialize_rally_object(result)

    def get_feature(self, formatted_id: str) -> dict:
        """Get a Feature by FormattedID.

        Args:
            formatted_id: e.g. "F200".

        Returns:
            dict of the feature.
        """
        response = self.rally.get("PortfolioItem/Feature", fetch=True,
                                  query=f'FormattedID = "{formatted_id}"')
        return _serialize_rally_object(response.next())

    def update_feature(self, formatted_id: str, **fields) -> dict:
        """Update a Feature.

        Args:
            formatted_id: e.g. "F200".
            **fields: Fields to update.

        Returns:
            dict of the updated feature.
        """
        feat = self.rally.get("PortfolioItem/Feature", fetch="ObjectID",
                              query=f'FormattedID = "{formatted_id}"').next()
        update_data = {"ObjectID": feat.ObjectID}
        update_data.update(self._resolve_fields(fields))
        result = self.rally.update("PortfolioItem/Feature", update_data)
        return _serialize_rally_object(result)

    def delete_feature(self, formatted_id: str) -> str:
        """Delete a Feature by FormattedID."""
        feat = self.rally.get("PortfolioItem/Feature", fetch="ObjectID",
                              query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("PortfolioItem/Feature", feat.ObjectID)
        return f"Deleted Feature {formatted_id}"

    def query_features(
        self,
        query: Optional[str] = None,
        state: Optional[str] = None,
        owner: Optional[str] = None,
        release: Optional[str] = None,
        order: str = "FormattedID",
        fetch_fields: Optional[list[str]] = None,
        max_results: int = 200,
    ) -> list[dict]:
        """Query Features with filters.

        Args:
            query: Raw query string.
            state: Filter by state.
            owner: Filter by owner.
            release: Filter by release.
            order: Sort order.
            fetch_fields: Fields to return.
            max_results: Max results.

        Returns:
            List of feature dicts.
        """
        conditions = []
        if query:
            conditions.append(query)
        if state:
            conditions.append(f'State.Name = "{state}"')
        if owner:
            conditions.append(f'Owner.Name = "{owner}"')
        if release:
            conditions.append(f'Release.Name = "{release}"')

        fetch = True if not fetch_fields else ",".join(fetch_fields)
        kwargs = {"fetch": fetch, "order": order}
        if conditions:
            kwargs["query"] = conditions

        response = self.rally.get("PortfolioItem/Feature", **kwargs)
        return _response_to_list(response, max_results)

    def get_feature_user_stories(self, formatted_id: str) -> list[dict]:
        """Get all User Stories under a Feature.

        Args:
            formatted_id: Feature ID (e.g., "F200").

        Returns:
            List of story dicts.
        """
        return self.query_user_stories(
            query=f'PortfolioItem.FormattedID = "{formatted_id}"'
        )

    # -----------------------------------------------------------------------
    # PORTFOLIO ITEMS: INITIATIVES
    # -----------------------------------------------------------------------

    def create_initiative(
        self,
        name: str,
        description: Optional[str] = None,
        owner: Optional[str] = None,
        state: Optional[str] = None,
        parent: Optional[str] = None,
        planned_start_date: Optional[str] = None,
        planned_end_date: Optional[str] = None,
        tags: Optional[list[str]] = None,
        custom_fields: Optional[dict] = None,
    ) -> dict:
        """Create a new Initiative (Portfolio Item).

        Args:
            name: Initiative title.
            description: HTML description.
            owner: Owner email or display name.
            state: Portfolio item state.
            parent: FormattedID of parent Theme.
            planned_start_date: ISO date (YYYY-MM-DD).
            planned_end_date: ISO date (YYYY-MM-DD).
            tags: List of tag names.
            custom_fields: Custom fields dict.

        Returns:
            dict of the created initiative.
        """
        data = _clean_kwargs({
            "Name": name,
            "Description": description,
            "PlannedStartDate": planned_start_date,
            "PlannedEndDate": planned_end_date,
        })
        if owner:
            data["Owner"] = owner
        if state:
            data["State"] = state
        if parent:
            data["Parent"] = self._find_artifact_ref("PortfolioItem/Theme", parent)
        if tags:
            data["Tags"] = [self._find_or_create_tag(t) for t in tags]
        if custom_fields:
            data.update(custom_fields)

        result = self.rally.create("PortfolioItem/Initiative", data)
        return _serialize_rally_object(result)

    def get_initiative(self, formatted_id: str) -> dict:
        """Get an Initiative by FormattedID."""
        response = self.rally.get("PortfolioItem/Initiative", fetch=True,
                                  query=f'FormattedID = "{formatted_id}"')
        return _serialize_rally_object(response.next())

    def update_initiative(self, formatted_id: str, **fields) -> dict:
        """Update an Initiative."""
        item = self.rally.get("PortfolioItem/Initiative", fetch="ObjectID",
                              query=f'FormattedID = "{formatted_id}"').next()
        update_data = {"ObjectID": item.ObjectID}
        update_data.update(self._resolve_fields(fields))
        result = self.rally.update("PortfolioItem/Initiative", update_data)
        return _serialize_rally_object(result)

    def delete_initiative(self, formatted_id: str) -> str:
        """Delete an Initiative by FormattedID."""
        item = self.rally.get("PortfolioItem/Initiative", fetch="ObjectID",
                              query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("PortfolioItem/Initiative", item.ObjectID)
        return f"Deleted Initiative {formatted_id}"

    def query_initiatives(
        self,
        query: Optional[str] = None,
        state: Optional[str] = None,
        owner: Optional[str] = None,
        order: str = "FormattedID",
        max_results: int = 200,
    ) -> list[dict]:
        """Query Initiatives with filters."""
        conditions = []
        if query:
            conditions.append(query)
        if state:
            conditions.append(f'State.Name = "{state}"')
        if owner:
            conditions.append(f'Owner.Name = "{owner}"')

        kwargs = {"fetch": True, "order": order}
        if conditions:
            kwargs["query"] = conditions

        response = self.rally.get("PortfolioItem/Initiative", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # PORTFOLIO ITEMS: THEMES
    # -----------------------------------------------------------------------

    def create_theme(self, name: str, description: Optional[str] = None,
                     owner: Optional[str] = None, state: Optional[str] = None,
                     custom_fields: Optional[dict] = None) -> dict:
        """Create a new Theme (top-level Portfolio Item)."""
        data = _clean_kwargs({"Name": name, "Description": description})
        if owner:
            data["Owner"] = owner
        if state:
            data["State"] = state
        if custom_fields:
            data.update(custom_fields)
        result = self.rally.create("PortfolioItem/Theme", data)
        return _serialize_rally_object(result)

    def get_theme(self, formatted_id: str) -> dict:
        """Get a Theme by FormattedID."""
        response = self.rally.get("PortfolioItem/Theme", fetch=True,
                                  query=f'FormattedID = "{formatted_id}"')
        return _serialize_rally_object(response.next())

    def update_theme(self, formatted_id: str, **fields) -> dict:
        """Update a Theme."""
        item = self.rally.get("PortfolioItem/Theme", fetch="ObjectID",
                              query=f'FormattedID = "{formatted_id}"').next()
        update_data = {"ObjectID": item.ObjectID}
        update_data.update(self._resolve_fields(fields))
        result = self.rally.update("PortfolioItem/Theme", update_data)
        return _serialize_rally_object(result)

    def delete_theme(self, formatted_id: str) -> str:
        """Delete a Theme by FormattedID."""
        item = self.rally.get("PortfolioItem/Theme", fetch="ObjectID",
                              query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("PortfolioItem/Theme", item.ObjectID)
        return f"Deleted Theme {formatted_id}"

    def query_themes(self, query: Optional[str] = None, order: str = "FormattedID",
                     max_results: int = 200) -> list[dict]:
        """Query Themes."""
        kwargs = {"fetch": True, "order": order}
        if query:
            kwargs["query"] = query
        response = self.rally.get("PortfolioItem/Theme", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # TEST CASES
    # -----------------------------------------------------------------------

    def create_test_case(
        self,
        name: str,
        work_product: Optional[str] = None,
        description: Optional[str] = None,
        owner: Optional[str] = None,
        method: str = "Manual",
        test_type: str = "Acceptance",
        priority: str = "Useful",
        pre_conditions: Optional[str] = None,
        post_conditions: Optional[str] = None,
        validation_input: Optional[str] = None,
        validation_expected_result: Optional[str] = None,
        tags: Optional[list[str]] = None,
        custom_fields: Optional[dict] = None,
    ) -> dict:
        """
        Create a new Test Case.

        Args:
            name: Test case name.
            work_product: FormattedID of associated story/defect.
            description: Test case description.
            owner: Owner email or name.
            method: Manual or Automated.
            test_type: Acceptance, Functional, Regression, etc.
            priority: Useful, Important, Critical.
            pre_conditions: Pre-conditions text.
            post_conditions: Post-conditions text.
            validation_input: Input for validation.
            validation_expected_result: Expected result.
            tags: Tag names.
            custom_fields: Custom fields dict.

        Returns:
            dict of the created test case.
        """
        data = _clean_kwargs({
            "Name": name,
            "Description": description,
            "Method": method,
            "Type": test_type,
            "Priority": priority,
            "PreConditions": pre_conditions,
            "PostConditions": post_conditions,
            "ValidationInput": validation_input,
            "ValidationExpectedResult": validation_expected_result,
        })
        if work_product:
            data["WorkProduct"] = self._find_artifact_ref_multi(work_product)
        if owner:
            data["Owner"] = owner
        if tags:
            data["Tags"] = [self._find_or_create_tag(t) for t in tags]
        if custom_fields:
            data.update(custom_fields)

        result = self.rally.create("TestCase", data)
        return _serialize_rally_object(result)

    def get_test_case(self, formatted_id: str) -> dict:
        """Get a Test Case by FormattedID."""
        response = self.rally.get("TestCase", fetch=True,
                                  query=f'FormattedID = "{formatted_id}"')
        return _serialize_rally_object(response.next())

    def update_test_case(self, formatted_id: str, **fields) -> dict:
        """Update a Test Case."""
        tc = self.rally.get("TestCase", fetch="ObjectID",
                            query=f'FormattedID = "{formatted_id}"').next()
        update_data = {"ObjectID": tc.ObjectID}
        update_data.update(self._resolve_fields(fields))
        result = self.rally.update("TestCase", update_data)
        return _serialize_rally_object(result)

    def delete_test_case(self, formatted_id: str) -> str:
        """Delete a Test Case by FormattedID."""
        tc = self.rally.get("TestCase", fetch="ObjectID",
                            query=f'FormattedID = "{formatted_id}"').next()
        self.rally.delete("TestCase", tc.ObjectID)
        return f"Deleted TestCase {formatted_id}"

    def query_test_cases(
        self,
        query: Optional[str] = None,
        method: Optional[str] = None,
        owner: Optional[str] = None,
        order: str = "FormattedID",
        max_results: int = 200,
    ) -> list[dict]:
        """Query Test Cases."""
        conditions = []
        if query:
            conditions.append(query)
        if method:
            conditions.append(f'Method = "{method}"')
        if owner:
            conditions.append(f'Owner.Name = "{owner}"')

        kwargs = {"fetch": True, "order": order}
        if conditions:
            kwargs["query"] = conditions
        response = self.rally.get("TestCase", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # TEST CASE RESULTS
    # -----------------------------------------------------------------------

    def add_test_case_result(
        self,
        test_case_id: str,
        verdict: str,
        build: Optional[str] = None,
        date: Optional[str] = None,
        notes: Optional[str] = None,
        duration: Optional[float] = None,
        tester: Optional[str] = None,
        custom_fields: Optional[dict] = None,
    ) -> dict:
        """
        Add a result to a Test Case.

        Args:
            test_case_id: FormattedID of the test case (e.g., "TC100").
            verdict: Pass, Fail, Blocked, Error, Inconclusive.
            build: Build number.
            date: ISO date string (YYYY-MM-DDTHH:MM:SSZ). Defaults to now.
            notes: Result notes.
            duration: Duration in seconds.
            tester: Tester email or name.
            custom_fields: Custom fields dict.

        Returns:
            dict of the created test case result.
        """
        tc_ref = self._find_artifact_ref("TestCase", test_case_id)
        data = _clean_kwargs({
            "TestCase": tc_ref,
            "Verdict": verdict,
            "Build": build,
            "Date": date or datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "Notes": notes,
            "Duration": duration,
        })
        if tester:
            data["Tester"] = tester
        if custom_fields:
            data.update(custom_fields)

        result = self.rally.create("TestCaseResult", data)
        return _serialize_rally_object(result)

    def query_test_case_results(
        self,
        test_case_id: Optional[str] = None,
        verdict: Optional[str] = None,
        order: str = "Date DESC",
        max_results: int = 200,
    ) -> list[dict]:
        """Query Test Case Results."""
        conditions = []
        if test_case_id:
            conditions.append(f'TestCase.FormattedID = "{test_case_id}"')
        if verdict:
            conditions.append(f'Verdict = "{verdict}"')

        kwargs = {"fetch": True, "order": order}
        if conditions:
            kwargs["query"] = conditions
        response = self.rally.get("TestCaseResult", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # TEST SETS
    # -----------------------------------------------------------------------

    def create_test_set(
        self, name: str, iteration: Optional[str] = None,
        owner: Optional[str] = None, description: Optional[str] = None,
        custom_fields: Optional[dict] = None,
    ) -> dict:
        """Create a new Test Set."""
        data = _clean_kwargs({"Name": name, "Description": description})
        if iteration:
            data["Iteration"] = self._find_iteration_ref(iteration)
        if owner:
            data["Owner"] = owner
        if custom_fields:
            data.update(custom_fields)
        result = self.rally.create("TestSet", data)
        return _serialize_rally_object(result)

    def get_test_set(self, formatted_id: str) -> dict:
        """Get a Test Set by FormattedID."""
        response = self.rally.get("TestSet", fetch=True,
                                  query=f'FormattedID = "{formatted_id}"')
        return _serialize_rally_object(response.next())

    def query_test_sets(self, query: Optional[str] = None,
                        order: str = "FormattedID",
                        max_results: int = 200) -> list[dict]:
        """Query Test Sets."""
        kwargs = {"fetch": True, "order": order}
        if query:
            kwargs["query"] = query
        response = self.rally.get("TestSet", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # ITERATIONS
    # -----------------------------------------------------------------------

    def create_iteration(
        self,
        name: str,
        start_date: str,
        end_date: str,
        state: str = "Planning",
        project: Optional[str] = None,
        notes: Optional[str] = None,
        planned_velocity: Optional[float] = None,
    ) -> dict:
        """
        Create a new Iteration (Sprint).

        Args:
            name: Iteration name.
            start_date: Start date (YYYY-MM-DD).
            end_date: End date (YYYY-MM-DD).
            state: Planning, Committed, Accepted.
            project: Project name.
            notes: Iteration notes.
            planned_velocity: Planned velocity (story points).

        Returns:
            dict of the created iteration.
        """
        data = _clean_kwargs({
            "Name": name,
            "StartDate": start_date,
            "EndDate": end_date,
            "State": state,
            "Notes": notes,
            "PlannedVelocity": planned_velocity,
        })
        if project:
            data["Project"] = self._find_project_ref(project)

        result = self.rally.create("Iteration", data)
        return _serialize_rally_object(result)

    def get_iteration(self, name: str) -> dict:
        """Get an Iteration by name."""
        response = self.rally.get("Iteration", fetch=True,
                                  query=f'Name = "{name}"')
        return _serialize_rally_object(response.next())

    def update_iteration(self, name: str, **fields) -> dict:
        """Update an Iteration by name."""
        itr = self.rally.get("Iteration", fetch="ObjectID",
                             query=f'Name = "{name}"').next()
        update_data = {"ObjectID": itr.ObjectID}
        update_data.update(fields)
        result = self.rally.update("Iteration", update_data)
        return _serialize_rally_object(result)

    def query_iterations(
        self,
        query: Optional[str] = None,
        state: Optional[str] = None,
        project: Optional[str] = None,
        order: str = "StartDate DESC",
        max_results: int = 50,
    ) -> list[dict]:
        """Query Iterations."""
        conditions = []
        if query:
            conditions.append(query)
        if state:
            conditions.append(f'State = "{state}"')

        kwargs = {"fetch": True, "order": order}
        if conditions:
            kwargs["query"] = conditions
        if project:
            kwargs["project"] = project
        response = self.rally.get("Iteration", **kwargs)
        return _response_to_list(response, max_results)

    def get_current_iteration(self) -> dict:
        """Get the current active iteration (today falls within start/end dates)."""
        today = datetime.utcnow().strftime("%Y-%m-%d")
        response = self.rally.get(
            "Iteration", fetch=True,
            query=[f'StartDate <= "{today}"', f'EndDate >= "{today}"'],
            order="StartDate DESC",
        )
        return _serialize_rally_object(response.next())

    def get_iteration_stories(self, iteration_name: str) -> list[dict]:
        """Get all stories in a given iteration."""
        return self.query_user_stories(iteration=iteration_name)

    # -----------------------------------------------------------------------
    # RELEASES
    # -----------------------------------------------------------------------

    def create_release(
        self,
        name: str,
        start_date: str,
        release_date: str,
        state: str = "Planning",
        project: Optional[str] = None,
        notes: Optional[str] = None,
        planned_velocity: Optional[float] = None,
    ) -> dict:
        """
        Create a new Release.

        Args:
            name: Release name.
            start_date: Start date (YYYY-MM-DD).
            release_date: Release date (YYYY-MM-DD).
            state: Planning, Active, Accepted.
            project: Project name.
            notes: Release notes.
            planned_velocity: Planned velocity.

        Returns:
            dict of the created release.
        """
        data = _clean_kwargs({
            "Name": name,
            "ReleaseStartDate": start_date,
            "ReleaseDate": release_date,
            "State": state,
            "Notes": notes,
            "PlannedVelocity": planned_velocity,
        })
        if project:
            data["Project"] = self._find_project_ref(project)

        result = self.rally.create("Release", data)
        return _serialize_rally_object(result)

    def get_release(self, name: str) -> dict:
        """Get a Release by name."""
        response = self.rally.get("Release", fetch=True,
                                  query=f'Name = "{name}"')
        return _serialize_rally_object(response.next())

    def update_release(self, name: str, **fields) -> dict:
        """Update a Release by name."""
        rel = self.rally.get("Release", fetch="ObjectID",
                             query=f'Name = "{name}"').next()
        update_data = {"ObjectID": rel.ObjectID}
        update_data.update(fields)
        result = self.rally.update("Release", update_data)
        return _serialize_rally_object(result)

    def query_releases(
        self,
        query: Optional[str] = None,
        state: Optional[str] = None,
        order: str = "ReleaseDate DESC",
        max_results: int = 50,
    ) -> list[dict]:
        """Query Releases."""
        conditions = []
        if query:
            conditions.append(query)
        if state:
            conditions.append(f'State = "{state}"')

        kwargs = {"fetch": True, "order": order}
        if conditions:
            kwargs["query"] = conditions
        response = self.rally.get("Release", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # ATTACHMENTS
    # -----------------------------------------------------------------------

    def add_attachment(
        self,
        artifact_id: str,
        file_path: str,
        content_type: Optional[str] = None,
    ) -> str:
        """
        Upload and attach a file to a Rally artifact.

        Args:
            artifact_id: FormattedID of the artifact (e.g., "US123", "DE456").
            file_path: Local path to the file to upload.
            content_type: MIME type (auto-detected if not provided).

        Returns:
            Confirmation message.
        """
        artifact = self._get_artifact_by_id(artifact_id)
        ct = content_type or self._guess_content_type(file_path)
        self.rally.addAttachment(artifact, file_path, ct)
        return f"Attached {os.path.basename(file_path)} to {artifact_id}"

    def get_attachments(self, artifact_id: str) -> list[dict]:
        """
        List all attachments on an artifact.

        Args:
            artifact_id: FormattedID (e.g., "US123").

        Returns:
            List of attachment info dicts (Name, Size, ContentType, CreationDate).
        """
        artifact = self._get_artifact_by_id(artifact_id)
        attachments = self.rally.getAttachments(artifact)
        results = []
        for att in attachments:
            results.append({
                "Name": getattr(att, "Name", None),
                "Size": getattr(att, "Size", None),
                "ContentType": getattr(att, "ContentType", None),
                "CreationDate": getattr(att, "CreationDate", None),
            })
        return results

    def download_attachment(self, artifact_id: str, filename: str, save_path: str) -> str:
        """
        Download an attachment from a Rally artifact.

        Args:
            artifact_id: FormattedID (e.g., "US123").
            filename: Name of the attachment to download.
            save_path: Local path to save the file to.

        Returns:
            Path to the saved file.
        """
        artifact = self._get_artifact_by_id(artifact_id)
        attachment = self.rally.getAttachment(artifact, filename)
        content = attachment.Content
        if isinstance(content, str):
            content = content.encode("utf-8")
        with open(save_path, "wb") as f:
            f.write(content)
        return f"Downloaded {filename} to {save_path}"

    # -----------------------------------------------------------------------
    # TAGS
    # -----------------------------------------------------------------------

    def create_tag(self, name: str) -> dict:
        """Create a new Tag.

        Args:
            name: Tag name.

        Returns:
            dict of the created tag.
        """
        result = self.rally.create("Tag", {"Name": name})
        return _serialize_rally_object(result)

    def query_tags(self, name_contains: Optional[str] = None,
                   max_results: int = 100) -> list[dict]:
        """Query Tags.

        Args:
            name_contains: Filter tags by name substring.
            max_results: Max results.

        Returns:
            List of tag dicts.
        """
        kwargs = {"fetch": True}
        if name_contains:
            kwargs["query"] = f'Name contains "{name_contains}"'
        response = self.rally.get("Tag", **kwargs)
        return _response_to_list(response, max_results)

    def add_tags_to_artifact(self, artifact_id: str, tag_names: list[str]) -> dict:
        """
        Add tags to an existing artifact.

        Args:
            artifact_id: FormattedID (e.g., "US123").
            tag_names: List of tag names to add.

        Returns:
            dict of the updated artifact.
        """
        entity_type = self._infer_entity_type(artifact_id)
        artifact = self.rally.get(entity_type, fetch="ObjectID,Tags",
                                  query=f'FormattedID = "{artifact_id}"').next()
        existing_tags = []
        try:
            for tag in artifact.Tags:
                existing_tags.append(tag.ref)
        except Exception:
            pass

        new_tags = [self._find_or_create_tag(t) for t in tag_names]
        all_tags = existing_tags + [t for t in new_tags if t not in existing_tags]

        update_data = {"ObjectID": artifact.ObjectID, "Tags": all_tags}
        result = self.rally.update(entity_type, update_data)
        return _serialize_rally_object(result)

    def remove_tags_from_artifact(self, artifact_id: str, tag_names: list[str]) -> dict:
        """
        Remove tags from an artifact.

        Args:
            artifact_id: FormattedID (e.g., "US123").
            tag_names: Tag names to remove.

        Returns:
            dict of the updated artifact.
        """
        entity_type = self._infer_entity_type(artifact_id)
        artifact = self.rally.get(entity_type, fetch="ObjectID,Tags",
                                  query=f'FormattedID = "{artifact_id}"').next()
        remove_set = set(t.lower() for t in tag_names)
        keep_tags = []
        try:
            for tag in artifact.Tags:
                if tag.Name.lower() not in remove_set:
                    keep_tags.append(tag.ref)
        except Exception:
            pass

        update_data = {"ObjectID": artifact.ObjectID, "Tags": keep_tags}
        result = self.rally.update(entity_type, update_data)
        return _serialize_rally_object(result)

    # -----------------------------------------------------------------------
    # USERS
    # -----------------------------------------------------------------------

    def get_current_user(self) -> dict:
        """Get the currently authenticated user's profile."""
        user = self.rally.getUserInfo()
        if isinstance(user, list) and user:
            return _serialize_rally_object(user[0])
        return _serialize_rally_object(user)

    def get_user_by_name(self, name: str) -> dict:
        """Get a user by display name."""
        response = self.rally.get("User", fetch=True,
                                  query=f'DisplayName = "{name}"')
        return _serialize_rally_object(response.next())

    def get_user_by_email(self, email: str) -> dict:
        """Get a user by email address."""
        response = self.rally.get("User", fetch=True,
                                  query=f'EmailAddress = "{email}"')
        return _serialize_rally_object(response.next())

    def query_users(self, query: Optional[str] = None,
                    max_results: int = 200) -> list[dict]:
        """Query Users.

        Args:
            query: Raw query string.
            max_results: Max results.

        Returns:
            List of user dicts.
        """
        kwargs = {"fetch": "DisplayName,EmailAddress,ObjectID,Disabled"}
        if query:
            kwargs["query"] = query
        response = self.rally.get("User", **kwargs)
        return _response_to_list(response, max_results)

    def get_team_members(self, project_name: Optional[str] = None) -> list[dict]:
        """Get team members for a project.

        Args:
            project_name: Project name (defaults to current project).

        Returns:
            List of user dicts.
        """
        kwargs = {"fetch": "DisplayName,EmailAddress,ObjectID"}
        if project_name:
            kwargs["project"] = project_name
        response = self.rally.get("User", **kwargs)
        return _response_to_list(response)

    # -----------------------------------------------------------------------
    # RANKING / REORDERING
    # -----------------------------------------------------------------------

    def rank_artifact_above(self, artifact_id: str, reference_id: str) -> str:
        """
        Rank an artifact above another artifact.

        Args:
            artifact_id: FormattedID of the item to move.
            reference_id: FormattedID of the reference item to rank above.

        Returns:
            Confirmation message.
        """
        self.rally.rankAbove(artifact_id, reference_id)
        return f"Ranked {artifact_id} above {reference_id}"

    def rank_artifact_below(self, artifact_id: str, reference_id: str) -> str:
        """
        Rank an artifact below another artifact.

        Args:
            artifact_id: FormattedID of the item to move.
            reference_id: FormattedID of the reference item to rank below.

        Returns:
            Confirmation message.
        """
        self.rally.rankBelow(artifact_id, reference_id)
        return f"Ranked {artifact_id} below {reference_id}"

    # -----------------------------------------------------------------------
    # ALLOWED VALUES & SCHEMA INTROSPECTION
    # -----------------------------------------------------------------------

    def get_allowed_values(self, entity_type: str, field_name: str) -> list[str]:
        """
        Get the allowed values for a field on an entity type.

        Args:
            entity_type: Rally entity type (e.g., "UserStory", "Defect").
            field_name: Field name (e.g., "ScheduleState", "Severity").

        Returns:
            List of allowed value strings.
        """
        values = self.rally.getAllowedValues(entity_type, field_name)
        return [str(v) for v in values]

    def get_entity_type_info(self, entity_type: str) -> dict:
        """
        Get schema information for a Rally entity type.

        Args:
            entity_type: Entity type name (e.g., "UserStory", "Defect").

        Returns:
            dict with type definition info.
        """
        type_def = self.rally.typedef(entity_type)
        return _serialize_rally_object(type_def)

    # -----------------------------------------------------------------------
    # CROSS-TYPE SEARCH
    # -----------------------------------------------------------------------

    def search_artifacts(
        self,
        search_text: str,
        artifact_types: Optional[list[str]] = None,
        max_results: int = 50,
    ) -> list[dict]:
        """
        Search across multiple artifact types by name/description.

        Args:
            search_text: Text to search for in Name and Description fields.
            artifact_types: List of types to search. Default: UserStory, Defect, Task.
            max_results: Max results per type.

        Returns:
            List of matching artifacts with their type.
        """
        if not artifact_types:
            artifact_types = ["UserStory", "Defect", "Task",
                              "PortfolioItem/Feature", "TestCase"]

        all_results = []
        for entity_type in artifact_types:
            try:
                response = self.rally.get(
                    entity_type, fetch="FormattedID,Name,ScheduleState,Owner,Project",
                    query=f'Name contains "{search_text}"',
                )
                for item in response:
                    if len(all_results) >= max_results:
                        break
                    d = _serialize_rally_object(item)
                    d["_type"] = entity_type
                    all_results.append(d)
            except Exception as e:
                logger.warning("Search failed for %s: %s", entity_type, e)

        return all_results

    def get_artifact(self, formatted_id: str) -> dict:
        """
        Get any artifact by FormattedID (auto-detects type).

        Args:
            formatted_id: e.g. "US123", "DE456", "TA789", "F200", "TC100".

        Returns:
            dict of the artifact.
        """
        entity_type = self._infer_entity_type(formatted_id)
        response = self.rally.get(entity_type, fetch=True,
                                  query=f'FormattedID = "{formatted_id}"')
        return _serialize_rally_object(response.next())

    # -----------------------------------------------------------------------
    # DEPENDENCIES (Predecessors / Successors)
    # -----------------------------------------------------------------------

    def add_predecessor(self, story_id: str, predecessor_id: str) -> dict:
        """
        Add a predecessor dependency to a user story.

        Args:
            story_id: FormattedID of the story (e.g., "US200").
            predecessor_id: FormattedID of the predecessor story (e.g., "US100").

        Returns:
            dict of the updated story.
        """
        story = self.rally.get("UserStory", fetch="ObjectID,Predecessors",
                               query=f'FormattedID = "{story_id}"').next()
        pred = self.rally.get("UserStory", fetch="ObjectID",
                              query=f'FormattedID = "{predecessor_id}"').next()

        existing = []
        try:
            for p in story.Predecessors:
                existing.append(p.ref)
        except Exception:
            pass
        existing.append(pred.ref)

        update_data = {"ObjectID": story.ObjectID, "Predecessors": existing}
        result = self.rally.update("UserStory", update_data)
        return _serialize_rally_object(result)

    def remove_predecessor(self, story_id: str, predecessor_id: str) -> dict:
        """Remove a predecessor dependency from a user story."""
        story = self.rally.get("UserStory", fetch="ObjectID,Predecessors",
                               query=f'FormattedID = "{story_id}"').next()
        pred = self.rally.get("UserStory", fetch="ObjectID",
                              query=f'FormattedID = "{predecessor_id}"').next()

        keep = []
        try:
            for p in story.Predecessors:
                if p.ObjectID != pred.ObjectID:
                    keep.append(p.ref)
        except Exception:
            pass

        update_data = {"ObjectID": story.ObjectID, "Predecessors": keep}
        result = self.rally.update("UserStory", update_data)
        return _serialize_rally_object(result)

    def get_predecessors(self, story_id: str) -> list[dict]:
        """Get all predecessors of a user story."""
        story = self.rally.get("UserStory", fetch="Predecessors",
                               query=f'FormattedID = "{story_id}"').next()
        results = []
        try:
            for pred in story.Predecessors:
                results.append(_serialize_rally_object(pred))
        except Exception:
            pass
        return results

    def get_successors(self, story_id: str) -> list[dict]:
        """Get all successors of a user story."""
        story = self.rally.get("UserStory", fetch="Successors",
                               query=f'FormattedID = "{story_id}"').next()
        results = []
        try:
            for succ in story.Successors:
                results.append(_serialize_rally_object(succ))
        except Exception:
            pass
        return results

    # -----------------------------------------------------------------------
    # CONVERSATION / DISCUSSIONS
    # -----------------------------------------------------------------------

    def add_discussion_post(self, artifact_id: str, text: str) -> dict:
        """
        Add a discussion comment to any artifact.

        Args:
            artifact_id: FormattedID (e.g., "US123").
            text: Comment text (HTML supported).

        Returns:
            dict of the created conversation post.
        """
        entity_type = self._infer_entity_type(artifact_id)
        artifact = self.rally.get(entity_type, fetch="ObjectID",
                                  query=f'FormattedID = "{artifact_id}"').next()
        data = {
            "Artifact": artifact.ref,
            "Text": text,
        }
        result = self.rally.create("ConversationPost", data)
        return _serialize_rally_object(result)

    def get_discussion_posts(self, artifact_id: str, max_results: int = 50) -> list[dict]:
        """
        Get all discussion posts on an artifact.

        Args:
            artifact_id: FormattedID (e.g., "US123").
            max_results: Max posts to return.

        Returns:
            List of discussion post dicts.
        """
        response = self.rally.get(
            "ConversationPost", fetch=True,
            query=f'Artifact.FormattedID = "{artifact_id}"',
            order="CreationDate DESC",
        )
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # DEFECT SUITES
    # -----------------------------------------------------------------------

    def create_defect_suite(
        self, name: str, description: Optional[str] = None,
        owner: Optional[str] = None, iteration: Optional[str] = None,
        schedule_state: str = "Defined", custom_fields: Optional[dict] = None,
    ) -> dict:
        """Create a Defect Suite."""
        data = _clean_kwargs({
            "Name": name, "Description": description,
            "ScheduleState": schedule_state,
        })
        if owner:
            data["Owner"] = owner
        if iteration:
            data["Iteration"] = self._find_iteration_ref(iteration)
        if custom_fields:
            data.update(custom_fields)
        result = self.rally.create("DefectSuite", data)
        return _serialize_rally_object(result)

    # -----------------------------------------------------------------------
    # MILESTONES
    # -----------------------------------------------------------------------

    def query_milestones(self, query: Optional[str] = None,
                         max_results: int = 50) -> list[dict]:
        """Query Milestones."""
        kwargs = {"fetch": True}
        if query:
            kwargs["query"] = query
        response = self.rally.get("Milestone", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # CHANGESETS (SCM Integration)
    # -----------------------------------------------------------------------

    def query_changesets(self, artifact_id: Optional[str] = None,
                         max_results: int = 50) -> list[dict]:
        """Query Changesets (SCM commits linked to artifacts)."""
        kwargs = {"fetch": True}
        if artifact_id:
            kwargs["query"] = f'Artifacts.FormattedID = "{artifact_id}"'
        response = self.rally.get("Changeset", **kwargs)
        return _response_to_list(response, max_results)

    # -----------------------------------------------------------------------
    # BULK / BATCH OPERATIONS
    # -----------------------------------------------------------------------

    def bulk_create_user_stories(self, stories: list[dict]) -> list[dict]:
        """
        Create multiple user stories in sequence.

        Args:
            stories: List of dicts, each containing story field values.
                     Each dict should have at least a 'name' key.

        Returns:
            List of created story dicts.
        """
        results = []
        for story_data in stories:
            name = story_data.pop("name")
            result = self.create_user_story(name=name, **story_data)
            results.append(result)
        return results

    def bulk_update_artifacts(self, updates: list[dict]) -> list[dict]:
        """
        Update multiple artifacts in sequence.

        Args:
            updates: List of dicts with 'formatted_id' and field updates.
                     Example: [{"formatted_id": "US123", "ScheduleState": "Completed"}]

        Returns:
            List of updated artifact dicts.
        """
        results = []
        for upd in updates:
            fid = upd.pop("formatted_id")
            entity_type = self._infer_entity_type(fid)
            artifact = self.rally.get(entity_type, fetch="ObjectID",
                                      query=f'FormattedID = "{fid}"').next()
            update_data = {"ObjectID": artifact.ObjectID}
            update_data.update(self._resolve_fields(upd))
            result = self.rally.update(entity_type, update_data)
            results.append(_serialize_rally_object(result))
        return results

    # -----------------------------------------------------------------------
    # REVISION HISTORY
    # -----------------------------------------------------------------------

    def get_revision_history(self, artifact_id: str, max_results: int = 20) -> list[dict]:
        """
        Get revision history for an artifact.

        Args:
            artifact_id: FormattedID (e.g., "US123").
            max_results: Max revisions to return.

        Returns:
            List of revision dicts with description and date.
        """
        entity_type = self._infer_entity_type(artifact_id)
        artifact = self.rally.get(entity_type, fetch="RevisionHistory",
                                  query=f'FormattedID = "{artifact_id}"').next()
        revisions = []
        try:
            rev_history = artifact.RevisionHistory
            response = self.rally.get("Revision", fetch=True,
                                      query=f'RevisionHistory.ObjectID = "{rev_history.oid}"',
                                      order="RevisionNumber DESC")
            revisions = _response_to_list(response, max_results)
        except Exception as e:
            logger.warning("Could not fetch revisions for %s: %s", artifact_id, e)
        return revisions

    # -----------------------------------------------------------------------
    # STATE TRANSITION HELPERS
    # -----------------------------------------------------------------------

    def move_story_to_state(self, formatted_id: str, schedule_state: str) -> dict:
        """Move a User Story to a specific schedule state.

        Args:
            formatted_id: Story ID (e.g., "US123").
            schedule_state: Target state (Defined, In-Progress, Completed, Accepted).

        Returns:
            dict of the updated story.
        """
        return self.update_user_story(formatted_id, ScheduleState=schedule_state)

    def block_artifact(self, formatted_id: str, reason: str) -> dict:
        """Mark an artifact as blocked.

        Args:
            formatted_id: Artifact ID.
            reason: Reason for blocking.

        Returns:
            dict of the updated artifact.
        """
        entity_type = self._infer_entity_type(formatted_id)
        artifact = self.rally.get(entity_type, fetch="ObjectID",
                                  query=f'FormattedID = "{formatted_id}"').next()
        update_data = {
            "ObjectID": artifact.ObjectID,
            "Blocked": True,
            "BlockedReason": reason,
        }
        result = self.rally.update(entity_type, update_data)
        return _serialize_rally_object(result)

    def unblock_artifact(self, formatted_id: str) -> dict:
        """Unblock an artifact.

        Args:
            formatted_id: Artifact ID.

        Returns:
            dict of the updated artifact.
        """
        entity_type = self._infer_entity_type(formatted_id)
        artifact = self.rally.get(entity_type, fetch="ObjectID",
                                  query=f'FormattedID = "{formatted_id}"').next()
        update_data = {
            "ObjectID": artifact.ObjectID,
            "Blocked": False,
            "BlockedReason": "",
        }
        result = self.rally.update(entity_type, update_data)
        return _serialize_rally_object(result)

    # -----------------------------------------------------------------------
    # SPRINT/ITERATION PLANNING HELPERS
    # -----------------------------------------------------------------------

    def assign_to_iteration(self, formatted_id: str, iteration_name: str) -> dict:
        """Assign an artifact to an iteration.

        Args:
            formatted_id: Artifact ID (e.g., "US123", "DE456").
            iteration_name: Name of the iteration.

        Returns:
            dict of the updated artifact.
        """
        entity_type = self._infer_entity_type(formatted_id)
        artifact = self.rally.get(entity_type, fetch="ObjectID",
                                  query=f'FormattedID = "{formatted_id}"').next()
        iter_ref = self._find_iteration_ref(iteration_name)
        update_data = {"ObjectID": artifact.ObjectID, "Iteration": iter_ref}
        result = self.rally.update(entity_type, update_data)
        return _serialize_rally_object(result)

    def assign_to_release(self, formatted_id: str, release_name: str) -> dict:
        """Assign an artifact to a release.

        Args:
            formatted_id: Artifact ID.
            release_name: Release name.

        Returns:
            dict of the updated artifact.
        """
        entity_type = self._infer_entity_type(formatted_id)
        artifact = self.rally.get(entity_type, fetch="ObjectID",
                                  query=f'FormattedID = "{formatted_id}"').next()
        rel_ref = self._find_release_ref(release_name)
        update_data = {"ObjectID": artifact.ObjectID, "Release": rel_ref}
        result = self.rally.update(entity_type, update_data)
        return _serialize_rally_object(result)

    def assign_owner(self, formatted_id: str, owner_name_or_email: str) -> dict:
        """Assign an owner to an artifact.

        Args:
            formatted_id: Artifact ID.
            owner_name_or_email: Owner display name or email.

        Returns:
            dict of the updated artifact.
        """
        entity_type = self._infer_entity_type(formatted_id)
        artifact = self.rally.get(entity_type, fetch="ObjectID",
                                  query=f'FormattedID = "{formatted_id}"').next()
        update_data = {"ObjectID": artifact.ObjectID, "Owner": owner_name_or_email}
        result = self.rally.update(entity_type, update_data)
        return _serialize_rally_object(result)

    # -----------------------------------------------------------------------
    # REPORTING HELPERS
    # -----------------------------------------------------------------------

    def get_iteration_burndown_data(self, iteration_name: str) -> dict:
        """
        Get burndown data for an iteration.

        Args:
            iteration_name: Iteration name.

        Returns:
            dict with total points, accepted points, story counts by state.
        """
        stories = self.query_user_stories(
            iteration=iteration_name,
            fetch_fields=["FormattedID", "Name", "PlanEstimate", "ScheduleState"],
        )
        total_points = sum(s.get("PlanEstimate", 0) or 0 for s in stories)
        state_counts = {}
        state_points = {}
        for s in stories:
            st = s.get("ScheduleState", "Unknown")
            state_counts[st] = state_counts.get(st, 0) + 1
            state_points[st] = state_points.get(st, 0) + (s.get("PlanEstimate", 0) or 0)

        return {
            "iteration": iteration_name,
            "total_stories": len(stories),
            "total_points": total_points,
            "state_counts": state_counts,
            "state_points": state_points,
        }

    def get_velocity_data(self, num_iterations: int = 5) -> list[dict]:
        """
        Get velocity data for recent iterations.

        Args:
            num_iterations: Number of past iterations to include.

        Returns:
            List of dicts with iteration name, planned points, accepted points.
        """
        iterations = self.query_iterations(
            order="EndDate DESC", max_results=num_iterations
        )
        results = []
        for itr in iterations:
            name = itr.get("Name", "")
            stories = self.query_user_stories(
                iteration=name,
                fetch_fields=["PlanEstimate", "ScheduleState"],
            )
            total = sum(s.get("PlanEstimate", 0) or 0 for s in stories)
            accepted = sum(
                (s.get("PlanEstimate", 0) or 0)
                for s in stories
                if s.get("ScheduleState") == "Accepted"
            )
            results.append({
                "iteration": name,
                "total_committed_points": total,
                "accepted_points": accepted,
                "story_count": len(stories),
            })
        return results

    # -----------------------------------------------------------------------
    # PRIVATE HELPER METHODS
    # -----------------------------------------------------------------------

    def _find_iteration_ref(self, name: str) -> str:
        """Find an iteration reference by name."""
        response = self.rally.get("Iteration", fetch="ObjectID",
                                  query=f'Name = "{name}"')
        itr = response.next()
        return itr.ref

    def _find_release_ref(self, name: str) -> str:
        """Find a release reference by name."""
        response = self.rally.get("Release", fetch="ObjectID",
                                  query=f'Name = "{name}"')
        rel = response.next()
        return rel.ref

    def _find_project_ref(self, name: str) -> str:
        """Find a project reference by name."""
        response = self.rally.get("Project", fetch="ObjectID",
                                  query=f'Name = "{name}"')
        proj = response.next()
        return proj.ref

    def _find_artifact_ref(self, entity_type: str, formatted_id: str) -> str:
        """Find an artifact reference by type and FormattedID."""
        response = self.rally.get(entity_type, fetch="ObjectID",
                                  query=f'FormattedID = "{formatted_id}"')
        obj = response.next()
        return obj.ref

    def _find_artifact_ref_multi(self, formatted_id: str) -> str:
        """Find an artifact reference, auto-detecting the entity type."""
        entity_type = self._infer_entity_type(formatted_id)
        return self._find_artifact_ref(entity_type, formatted_id)

    def _find_or_create_tag(self, name: str) -> str:
        """Find a tag by name, or create it if it doesn't exist."""
        try:
            response = self.rally.get("Tag", fetch="ObjectID",
                                      query=f'Name = "{name}"')
            tag = response.next()
            return tag.ref
        except Exception:
            tag = self.rally.create("Tag", {"Name": name})
            return tag.ref

    def _get_artifact_by_id(self, formatted_id: str):
        """Get a raw pyral artifact object by FormattedID."""
        entity_type = self._infer_entity_type(formatted_id)
        response = self.rally.get(entity_type, fetch=True,
                                  query=f'FormattedID = "{formatted_id}"')
        return response.next()

    def _infer_entity_type(self, formatted_id: str) -> str:
        """Infer the Rally entity type from a FormattedID prefix."""
        prefix_map = {
            "US": "UserStory",
            "S": "UserStory",
            "DE": "Defect",
            "TA": "Task",
            "TC": "TestCase",
            "TS": "TestSet",
            "F": "PortfolioItem/Feature",
            "I": "PortfolioItem/Initiative",
            "TH": "PortfolioItem/Theme",
            "DS": "DefectSuite",
        }
        prefix = ""
        for char in formatted_id:
            if char.isdigit():
                break
            prefix += char
        entity_type = prefix_map.get(prefix)
        if not entity_type:
            raise ValueError(
                f"Cannot infer entity type from FormattedID '{formatted_id}'. "
                f"Known prefixes: {list(prefix_map.keys())}"
            )
        return entity_type

    def _resolve_fields(self, fields: dict) -> dict:
        """Resolve high-level field names to Rally references where needed."""
        resolved = {}
        for key, value in fields.items():
            if key == "Iteration" and isinstance(value, str):
                resolved["Iteration"] = self._find_iteration_ref(value)
            elif key == "Release" and isinstance(value, str):
                resolved["Release"] = self._find_release_ref(value)
            elif key == "Project" and isinstance(value, str):
                resolved["Project"] = self._find_project_ref(value)
            elif key == "Tags" and isinstance(value, list):
                resolved["Tags"] = [self._find_or_create_tag(t) for t in value]
            else:
                resolved[key] = value
        return resolved

    @staticmethod
    def _guess_content_type(file_path: str) -> str:
        """Guess the MIME content type from file extension."""
        ext_map = {
            ".pdf": "application/pdf",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".txt": "text/plain",
            ".csv": "text/csv",
            ".json": "application/json",
            ".xml": "application/xml",
            ".html": "text/html",
            ".doc": "application/msword",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".xls": "application/vnd.ms-excel",
            ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ".zip": "application/zip",
        }
        ext = os.path.splitext(file_path)[1].lower()
        return ext_map.get(ext, "application/octet-stream")


# ---------------------------------------------------------------------------
# Google ADK Tool Definitions
# ---------------------------------------------------------------------------
# Below are standalone function definitions suitable for registering as
# tools in Google Agent Development Kit (ADK). Each wraps the RallyTools
# class methods with clear descriptions for the LLM.

def get_rally_adk_tool_definitions() -> list[dict]:
    """
    Returns a list of tool definition dicts for Google ADK registration.

    Each dict contains:
      - name: tool function name
      - description: what the tool does
      - parameters: JSON Schema of parameters

    Usage with Google ADK:
        from google.adk import Agent
        tools = get_rally_adk_tool_definitions()
        agent = Agent(tools=tools)
    """
    return [
        {
            "name": "create_user_story",
            "description": "Create a new User Story in Rally with specified fields like name, description, owner, state, estimate, iteration, release, tags, and custom fields.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Story title (required)"},
                    "description": {"type": "string", "description": "HTML description"},
                    "owner": {"type": "string", "description": "Owner email or name"},
                    "schedule_state": {"type": "string", "enum": ["Defined", "In-Progress", "Completed", "Accepted"]},
                    "plan_estimate": {"type": "number", "description": "Story points"},
                    "iteration": {"type": "string", "description": "Iteration name"},
                    "release": {"type": "string", "description": "Release name"},
                    "tags": {"type": "array", "items": {"type": "string"}, "description": "Tag names"},
                    "blocked": {"type": "boolean"},
                    "blocked_reason": {"type": "string"},
                },
                "required": ["name"],
            },
        },
        {
            "name": "get_user_story",
            "description": "Retrieve a User Story by its FormattedID (e.g., US123).",
            "parameters": {
                "type": "object",
                "properties": {
                    "formatted_id": {"type": "string", "description": "Story ID like US123"},
                },
                "required": ["formatted_id"],
            },
        },
        {
            "name": "update_user_story",
            "description": "Update fields on an existing User Story. Pass any fields to change.",
            "parameters": {
                "type": "object",
                "properties": {
                    "formatted_id": {"type": "string", "description": "Story ID like US123"},
                    "Name": {"type": "string"},
                    "Description": {"type": "string"},
                    "ScheduleState": {"type": "string"},
                    "PlanEstimate": {"type": "number"},
                    "Owner": {"type": "string"},
                    "Blocked": {"type": "boolean"},
                },
                "required": ["formatted_id"],
            },
        },
        {
            "name": "query_user_stories",
            "description": "Search for User Stories with filters like state, iteration, release, owner, tags.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Raw Rally query"},
                    "schedule_state": {"type": "string"},
                    "iteration": {"type": "string"},
                    "release": {"type": "string"},
                    "owner": {"type": "string"},
                    "max_results": {"type": "integer", "default": 200},
                },
            },
        },
        {
            "name": "create_defect",
            "description": "Create a new Defect (bug) in Rally.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Defect title"},
                    "description": {"type": "string"},
                    "severity": {"type": "string"},
                    "priority": {"type": "string"},
                    "owner": {"type": "string"},
                    "state": {"type": "string"},
                },
                "required": ["name"],
            },
        },
        {
            "name": "query_defects",
            "description": "Search for Defects with filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "state": {"type": "string"},
                    "severity": {"type": "string"},
                    "priority": {"type": "string"},
                    "owner": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
            },
        },
        {
            "name": "create_task",
            "description": "Create a Task under a User Story or Defect.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "work_product": {"type": "string", "description": "Parent story/defect FormattedID"},
                    "estimate": {"type": "number", "description": "Estimated hours"},
                    "state": {"type": "string", "enum": ["Defined", "In-Progress", "Completed"]},
                    "owner": {"type": "string"},
                },
                "required": ["name", "work_product"],
            },
        },
        {
            "name": "search_artifacts",
            "description": "Search across all Rally artifact types (stories, defects, tasks, features) by name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "search_text": {"type": "string", "description": "Text to search for"},
                    "max_results": {"type": "integer", "default": 50},
                },
                "required": ["search_text"],
            },
        },
        {
            "name": "get_artifact",
            "description": "Get any Rally artifact by its FormattedID (auto-detects type).",
            "parameters": {
                "type": "object",
                "properties": {
                    "formatted_id": {"type": "string", "description": "e.g. US123, DE456, TA789, F200"},
                },
                "required": ["formatted_id"],
            },
        },
        {
            "name": "assign_to_iteration",
            "description": "Assign a story, defect, or task to a specific iteration/sprint.",
            "parameters": {
                "type": "object",
                "properties": {
                    "formatted_id": {"type": "string"},
                    "iteration_name": {"type": "string"},
                },
                "required": ["formatted_id", "iteration_name"],
            },
        },
        {
            "name": "move_story_to_state",
            "description": "Change a User Story's schedule state (Defined, In-Progress, Completed, Accepted).",
            "parameters": {
                "type": "object",
                "properties": {
                    "formatted_id": {"type": "string"},
                    "schedule_state": {"type": "string"},
                },
                "required": ["formatted_id", "schedule_state"],
            },
        },
        {
            "name": "add_discussion_post",
            "description": "Add a comment/discussion post to any Rally artifact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_id": {"type": "string"},
                    "text": {"type": "string", "description": "Comment text (HTML supported)"},
                },
                "required": ["artifact_id", "text"],
            },
        },
        {
            "name": "get_current_iteration",
            "description": "Get the current active iteration/sprint.",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "get_iteration_burndown_data",
            "description": "Get burndown statistics for a specific iteration.",
            "parameters": {
                "type": "object",
                "properties": {
                    "iteration_name": {"type": "string"},
                },
                "required": ["iteration_name"],
            },
        },
        {
            "name": "get_velocity_data",
            "description": "Get velocity data for recent iterations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "num_iterations": {"type": "integer", "default": 5},
                },
            },
        },
        {
            "name": "add_attachment",
            "description": "Upload and attach a file to a Rally artifact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_id": {"type": "string"},
                    "file_path": {"type": "string"},
                },
                "required": ["artifact_id", "file_path"],
            },
        },
        {
            "name": "create_feature",
            "description": "Create a new Feature (Portfolio Item) in Rally.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "owner": {"type": "string"},
                    "parent": {"type": "string", "description": "Parent Initiative FormattedID"},
                },
                "required": ["name"],
            },
        },
        {
            "name": "create_initiative",
            "description": "Create a new Initiative (Portfolio Item) in Rally.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "owner": {"type": "string"},
                },
                "required": ["name"],
            },
        },
        {
            "name": "block_artifact",
            "description": "Mark any Rally artifact as blocked with a reason.",
            "parameters": {
                "type": "object",
                "properties": {
                    "formatted_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["formatted_id", "reason"],
            },
        },
        {
            "name": "assign_owner",
            "description": "Assign an owner to any Rally artifact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "formatted_id": {"type": "string"},
                    "owner_name_or_email": {"type": "string"},
                },
                "required": ["formatted_id", "owner_name_or_email"],
            },
        },
    ]
