import os
import stat
import tempfile
from pathlib import Path
from typing import Optional
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

# Phase 2 requirement: Request gmail.readonly and gmail.compose scopes
SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
]


def _has_required_scopes(creds: Credentials) -> bool:
    """Check if the provided credentials contain all required scopes.

    Handles edge cases:
    - None credentials
    - None or empty scopes list
    - Credentials missing scopes attribute
    - Partial scope coverage
    """
    if not creds:
        return False

    # Safely get scopes - Credentials may not have scopes attribute or it may be None
    scopes = getattr(creds, "scopes", None)
    if not scopes:
        return False

    # Ensure we're working with a list-like object
    try:
        scope_set = set(scopes)
    except TypeError:
        return False

    return all(scope in scope_set for scope in SCOPES)


def _write_token_file_securely(token_path: Path, token_json: str) -> None:
    """Write token file with restrictive permissions (0600).

    Uses atomic write with tempfile to avoid brief exposure of permissive permissions.
    """
    # Ensure parent directory exists with 0700 permissions
    token_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Write to a temporary file first, then atomically rename
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=token_path.parent,
        delete=False,
        prefix=".token_",
        suffix=".tmp",
    ) as tmp_file:
        tmp_file.write(token_json)
        tmp_path = Path(tmp_file.name)

    try:
        # Set restrictive permissions on the temp file before rename
        os.chmod(tmp_path, 0o600)
        # Atomic replace
        tmp_path.replace(token_path)
    except Exception:
        # Clean up temp file on failure
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def get_gmail_credentials(credentials_path: Path, token_path: Path) -> Credentials:
    """Obtain or refresh Gmail OAuth2 credentials.

    Handles token refresh, scope migration, and provides instructions if missing.
    Preserves existing token on failed reauthorization.
    """
    creds: Optional[Credentials] = None

    if token_path.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
        except Exception as err:
            print(f"Warning: Failed to load existing token from {token_path}: {err}")
            creds = None

    # Check if we have valid credentials with the required scopes
    if creds and creds.valid and _has_required_scopes(creds):
        return creds

    # If creds exist but are invalid/expired or missing scopes, refresh or re-auth
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            # Verify scopes after refresh (refresh might not add new scopes)
            if _has_required_scopes(creds):
                _write_token_file_securely(token_path, creds.to_json())
                return creds
            else:
                print("Token refreshed but missing required scopes. Re-authenticating...")
                creds = None
        except Exception as refresh_err:
            print(f"Token refresh failed ({refresh_err}). Re-authenticating...")
            creds = None

    # If we need new authorization, preserve old token until new one succeeds
    if not credentials_path.exists():
        raise FileNotFoundError(
            f"OAuth credentials file not found at '{credentials_path}'.\n"
            "Please download your OAuth 2.0 Client ID credentials from Google Cloud Console "
            "and save them as 'credentials.json' in the project directory."
        )

    # Perform new flow
    flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), SCOPES)
    new_creds = flow.run_local_server(port=0)

    # Verify new credentials have required scopes before saving
    if not _has_required_scopes(new_creds):
        raise RuntimeError(
            f"New credentials do not contain required scopes. "
            f"Expected: {SCOPES}, Got: {getattr(new_creds, 'scopes', 'None')}"
        )

    # Save credentials for next run using secure write
    _write_token_file_securely(token_path, new_creds.to_json())

    return new_creds
