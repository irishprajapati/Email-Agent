"""Gmail API adapter — narrow interface for draft creation.

The GmailAdapter protocol defines the minimal surface area the
DraftService needs: create a draft and fetch a draft. Sending,
forwarding, removing, and trashing are NOT part of this interface
by design.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class GmailAdapter(Protocol):
    """Narrow protocol for Gmail draft operations.

    Only two operations: create a draft and fetch a draft. Sending,
    forwarding, removing, and trashing are NOT part of this interface
    by design. The DraftService depends on this protocol, never on
    the concrete googleapiclient Resource.
    """

    def create_draft(self, user_id: str, raw_message_base64url: str) -> str:
        """Create a Gmail draft from a base64url-encoded raw message.

        Args:
            user_id: Gmail user ID (typically "me").
            raw_message_base64url: Base64url-encoded RFC 5322 message.

        Returns:
            The Gmail draft ID string.
        """
        ...

    def get_draft(
        self, user_id: str, draft_id: str, format: str = "full"
    ) -> dict:
        """Fetch a Gmail draft by ID.

        Args:
            user_id: Gmail user ID (typically "me").
            draft_id: The draft ID to fetch.
            format: The Gmail API format parameter for the response
                ("full", "metadata", or "minimal"). Defaults to "full".

        Returns:
            The draft resource dict from the Gmail API.
        """
        ...

    def list_drafts(self, user_id: str, query: Optional[str] = None) -> list[dict]:
        """List Gmail drafts matching an optional Gmail search query.

        Args:
            user_id: Gmail user ID (typically "me").
            query: A Gmail search query string, e.g.
                'has:header X-Draft-Operation-ID:<operation_id>' to find
                drafts by correlation header. May be None to list all.

        Returns:
            A list of draft resource dicts from the Gmail API.
        """
        ...


class GmailApiAdapter:
    """Concrete GmailAdapter implementation wrapping googleapiclient.

    The DraftService never touches the raw googleapiclient Resource —
    it only interacts through this adapter, which exposes only
    create_draft and get_draft.
    """

    def __init__(self, service) -> None:
        """Wrap an existing Gmail API service resource.

        Args:
            service: A googleapiclient.discovery.Resource for Gmail v1.
        """
        self._service = service

    def create_draft(self, user_id: str, raw_message_base64url: str) -> str:
        body = {"message": {"raw": raw_message_base64url}}
        result = (
            self._service.users()
            .drafts()
            .create(userId=user_id, body=body)
            .execute()
        )
        return str(result.get("id", ""))

    def get_draft(self, user_id: str, draft_id: str, format: str = "full") -> dict:
        return (
            self._service.users()
            .drafts()
            .get(userId=user_id, id=draft_id, format=format)
            .execute()
        )

    def list_drafts(self, user_id: str, query: Optional[str] = None) -> list[dict]:
        result = self._service.users().drafts().list(userId=user_id).execute()
        drafts = result.get("drafts", [])
        out: list[dict] = []
        for draft in drafts:
            did = draft.get("id", "")
            if not did:
                continue
            detail = self.get_draft(user_id, did, format="full")
            out.append(detail)
        return out
