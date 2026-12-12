import os
from pathlib import Path
from typing import Optional
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

# Phase 1 requirement: Request ONLY gmail.readonly scope
SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


def get_gmail_credentials(credentials_path: Path, token_path: Path) -> Credentials:
    """Obtain or refresh Gmail OAuth2 credentials.

    Phase 1 Scope: Readonly only.
    Handles token refresh and provides clear instructions if credentials.json is missing.
    """
    creds: Optional[Credentials] = None

    if token_path.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
        except Exception as err:
            print(f"Warning: Failed to load existing token from {token_path}: {err}")
            creds = None

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
            except Exception as refresh_err:
                print(f"Token refresh failed ({refresh_err}). Re-authenticating...")
                creds = None

        if not creds:
            if not credentials_path.exists():
                raise FileNotFoundError(
                    f"OAuth credentials file not found at '{credentials_path}'.\n"
                    "Please download your OAuth 2.0 Client ID credentials from Google Cloud Console "
                    "and save them as 'credentials.json' in the project directory."
                )

            flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), SCOPES)
            creds = flow.run_local_server(port=0)

        # Save credentials for next run
        with open(token_path, "w", encoding="utf-8") as token_file:
            token_file.write(creds.to_json())

    return creds
