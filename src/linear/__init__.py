"""Linear API client — fetch tickets, post comments."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import requests

GRAPHQL_URL = "https://api.linear.app/graphql"


class LinearClient:
    """Minimal GraphQL client for Linear."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("LINEAR_API_KEY", "")
        if not self.api_key:
            raise ValueError("LINEAR_API_KEY is required")

        self._headers = {
            "Content-Type": "application/json",
            "Authorization": self.api_key,
        }

    def graphql(self, query: str, variables: dict | None = None) -> dict[str, Any]:
        """Send a GraphQL request and return the data payload."""
        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables

        resp = requests.post(GRAPHQL_URL, json=payload, headers=self._headers, timeout=30)
        resp.raise_for_status()

        body = resp.json()
        if body.get("errors"):
            msgs = "; ".join(e.get("message", "unknown error") for e in body["errors"])
            raise RuntimeError(f"Linear GraphQL error: {msgs}")

        return body.get("data", {})

    def get_issue(self, issue_id: str) -> dict[str, Any]:
        """Fetch a single issue by ID (e.g. "FRO-154" or the UUID)."""
        query = """
        query FetchIssue($id: String!) {
          issue(id: $id) {
            id
            identifier
            title
            description
            url
            createdAt
            updatedAt
            state { id name type }
            team { id key name }
            project { id name state }
            assignee { id name email }
            creator { id name email }
            labels { nodes { id name } }
            comments(first: 50) {
              nodes { id body createdAt user { name email } }
            }
          }
        }
        """
        data = self.graphql(query, {"id": issue_id})
        issue = data.get("issue")
        if not issue:
            raise ValueError(f"No Linear issue found for {issue_id}")
        return issue

    def list_new_issues(
        self,
        team_key: str,
        state: str = "Unstarted",
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        """List issues in a given state, optionally since a timestamp."""
        filter_args: dict[str, Any] = {"team": {"key": {"eq": team_key}}, "state": {"name": {"eq": state}}}
        query = """
        query($filter: IssueFilter) {
          issues(first: 50, filter: $filter) {
            nodes {
              id identifier title description createdAt updatedAt
              state { name }
              team { key }
              project { id name state }
              labels { nodes { name } }
            }
          }
        }
        """
        data = self.graphql(query, {"filter": filter_args})
        issues = data.get("issues", {}).get("nodes", [])

        if since:
            issues = [i for i in issues if i.get("createdAt", "") > since]

        return issues

    def post_comment(self, issue_id: str, body: str) -> dict[str, Any]:
        """Post a comment to an issue."""
        query = """
        mutation($issueId: String!, $body: String!) {
          commentCreate(input: { issueId: $issueId, body: $body }) {
            success
            comment { id url }
          }
        }
        """
        data = self.graphql(query, {"issueId": issue_id, "body": body})
        result = data.get("commentCreate", {})
        if not result.get("success"):
            raise RuntimeError("Linear did not confirm comment creation")
        return result["comment"]
