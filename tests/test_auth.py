"""Comprehensive OAuth authentication tests for email-agent."""

import os
import stat
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
import pytest
from google.oauth2.credentials import Credentials
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from email_agent.auth import (
    get_gmail_credentials,
    SCOPES,
    _has_required_scopes,
    _write_token_file_securely,
)


class TestHasRequiredScopes:
    """Tests for the _has_required_scopes helper function."""

    def test_valid_credentials_with_all_scopes(self):
        """Valid credentials containing all required scopes should return True."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.scopes = SCOPES
        assert _has_required_scopes(mock_creds) is True

    def test_valid_credentials_with_extra_scopes(self):
        """Credentials with required scopes plus extra should return True."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.scopes = SCOPES + ["https://www.googleapis.com/auth/gmail.modify"]
        assert _has_required_scopes(mock_creds) is True

    def test_missing_compose_scope(self):
        """Credentials with only readonly scope should return False."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]
        assert _has_required_scopes(mock_creds) is False

    def test_missing_readonly_scope(self):
        """Credentials with only compose scope should return False."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.scopes = ["https://www.googleapis.com/auth/gmail.compose"]
        assert _has_required_scopes(mock_creds) is False

    def test_empty_scopes_list(self):
        """Empty scopes list should return False."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.scopes = []
        assert _has_required_scopes(mock_creds) is False

    def test_none_scopes(self):
        """None scopes should return False."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.scopes = None
        assert _has_required_scopes(mock_creds) is False

    def test_none_credentials(self):
        """None credentials should return False."""
        assert _has_required_scopes(None) is False

    def test_missing_scopes_attribute(self):
        """Credentials without scopes attribute should return False."""
        mock_creds = MagicMock(spec=Credentials)
        # Remove scopes attribute
        del mock_creds.scopes
        assert _has_required_scopes(mock_creds) is False


class TestWriteTokenFileSecurely:
    """Tests for the _write_token_file_securely function."""

    def test_token_file_permissions_0600(self, tmp_path):
        """Token file should be created with 0600 permissions."""
        token_path = tmp_path / "token.json"
        token_content = '{"token": "test", "scopes": ["scope1", "scope2"]}'

        _write_token_file_securely(token_path, token_content)

        # Check file exists
        assert token_path.exists()

        # Check permissions are 0600 (owner read/write only)
        file_stat = token_path.stat()
        permissions = stat.S_IMODE(file_stat.st_mode)
        assert permissions == 0o600, f"Expected 0600, got {oct(permissions)}"

    def test_token_file_content_preserved(self, tmp_path):
        """Token file content should be preserved exactly."""
        token_path = tmp_path / "token.json"
        token_content = '{"access_token": "abc123", "refresh_token": "def456", "scopes": ["scope1"]}'

        _write_token_file_securely(token_path, token_content)

        actual_content = token_path.read_text(encoding="utf-8")
        assert actual_content == token_content

    def test_parent_directory_created_with_0700(self, tmp_path):
        """Parent directory should be created with 0700 permissions."""
        nested_dir = tmp_path / "nested" / "deep" / "dir"
        token_path = nested_dir / "token.json"
        token_content = '{"token": "test"}'

        _write_token_file_securely(token_path, token_content)

        assert token_path.exists()
        dir_stat = nested_dir.stat()
        dir_permissions = stat.S_IMODE(dir_stat.st_mode)
        assert dir_permissions == 0o700, f"Expected 0700, got {oct(dir_permissions)}"

    def test_atomic_write_no_partial_file_on_error(self, tmp_path):
        """Failed write should not leave partial files."""
        token_path = tmp_path / "token.json"
        token_content = '{"token": "test"}'

        # Mock chmod to fail
        with patch("os.chmod", side_effect=OSError("Permission denied")):
            with pytest.raises(OSError):
                _write_token_file_securely(token_path, token_content)

        # No temp file should remain
        temp_files = list(tmp_path.glob(".token_*.tmp"))
        assert len(temp_files) == 0, "Temp files should be cleaned up on failure"

    def test_directory_permissions_only_on_application_owned_directory(self, tmp_path):
        """0700 directory permissions should only apply to newly created app-owned directories, not pre-existing ones."""
        # Create a pre-existing directory (simulating user-configured location)
        preexisting_dir = tmp_path / "preexisting"
        preexisting_dir.mkdir(mode=0o755)  # User's preferred permissions
        token_path = preexisting_dir / "token.json"
        token_content = '{"token": "test"}'

        _write_token_file_securely(token_path, token_content)

        # File should have 0600
        file_stat = token_path.stat()
        assert stat.S_IMODE(file_stat.st_mode) == 0o600

        # Pre-existing directory permissions should NOT be changed
        dir_stat = preexisting_dir.stat()
        assert stat.S_IMODE(dir_stat.st_mode) == 0o755, "Pre-existing directory permissions should not be modified"


class TestGetGmailCredentials:
    """Tests for the get_gmail_credentials function."""

    # Scenario 1: Valid credentials with both scopes
    def test_valid_credentials_with_both_scopes(self):
        """Should return existing credentials without re-auth when valid and complete."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = True
        mock_creds.scopes = SCOPES

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("pathlib.Path.exists", return_value=True):
            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))
            assert creds == mock_creds

    # Scenario 2: Read-only credentials requiring reauthorization
    def test_readonly_credentials_requires_reauth(self):
        """Read-only credentials should trigger re-authorization."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = True
        mock_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]
        mock_creds.expired = False

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("builtins.open", MagicMock()), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = SCOPES
            mock_flow.run_local_server.return_value = new_creds

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))
            assert mock_flow.run_local_server.called
            assert mock_write.called

    # Scenario 3: Expired credentials with successful refresh
    def test_expired_credentials_successful_refresh(self):
        """Expired credentials with refresh token should refresh and verify scopes."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token_123"
        mock_creds.scopes = SCOPES

        def refresh_side_effect(request):
            # Simulate in-place credential update, including valid=True
            mock_creds.valid = True
            mock_creds.expired = False
            mock_creds.token = "new_access_token"
            mock_creds.expiry = None

        mock_creds.refresh = MagicMock(side_effect=refresh_side_effect)

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.Request") as mock_request_class, \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_request_instance = MagicMock()
            mock_request_class.return_value = mock_request_instance

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))

            assert creds == mock_creds
            assert mock_creds.valid is True
            # Assert refresh() was called exactly once with the expected Request object
            mock_creds.refresh.assert_called_once_with(mock_request_instance)
            assert mock_write.called

    # Scenario 3b: Refresh failure with RefreshError
    def test_refresh_failure_raises_refresh_error(self):
        """Refresh failure with RefreshError should trigger re-authorization attempt."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token_123"
        mock_creds.scopes = SCOPES
        mock_creds.refresh.side_effect = RefreshError("Failed to refresh")

        # Mock re-auth failure to check that old token is untouched if re-auth also fails
        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.Request"), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            mock_flow.run_local_server.side_effect = Exception("Re-auth failed")

            with pytest.raises(Exception, match="Re-auth failed"):
                get_gmail_credentials(Path("creds.json"), Path("token.json"))

            assert not mock_write.called

    # Scenario 4: Expired credentials with failed refresh (RefreshError)
    def test_expired_credentials_failed_refresh(self):
        """Failed refresh (RefreshError) should trigger re-authorization."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token_123"
        mock_creds.scopes = SCOPES

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.Request"), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("builtins.open", MagicMock()), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_creds.refresh.side_effect = RefreshError("Token expired")
            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = SCOPES
            mock_flow.run_local_server.return_value = new_creds

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))
            assert mock_flow.run_local_server.called
            assert mock_write.called

    # Scenario 4b: Refresh failure preserves original token
    def test_refresh_failure_preserves_original_token(self):
        """Failed refresh should not overwrite the token file."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token_123"
        mock_creds.scopes = SCOPES

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.Request"), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_creds.refresh.side_effect = RefreshError("Network error")
            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            mock_flow.run_local_server.side_effect = Exception("User cancelled re-auth")

            with pytest.raises(Exception, match="User cancelled re-auth"):
                get_gmail_credentials(Path("creds.json"), Path("token.json"))

            # Token file should not be written when both refresh and re-auth fail
            assert not mock_write.called, "Token file should not be written on failed auth"

    # Scenario 5: Missing refresh token
    def test_missing_refresh_token_triggers_reauth(self):
        """Expired credentials without refresh token should trigger re-authorization."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = None  # No refresh token
        mock_creds.scopes = SCOPES

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("builtins.open", MagicMock()), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = SCOPES
            mock_flow.run_local_server.return_value = new_creds

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))
            assert mock_flow.run_local_server.called
            assert not mock_creds.refresh.called
            assert mock_write.called

    # Scenario 6: Revoked credentials (refresh fails with invalid_grant)
    def test_revoked_credentials_triggers_reauth(self):
        """Revoked credentials should trigger re-authorization."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "refresh_token_123"
        mock_creds.scopes = SCOPES

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.Request"), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("builtins.open", MagicMock()), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            # Simulate revoked token error
            mock_creds.refresh.side_effect = RefreshError("invalid_grant")
            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = SCOPES
            mock_flow.run_local_server.return_value = new_creds

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))
            assert mock_flow.run_local_server.called
            assert mock_write.called

    # Scenario 7: Missing token file
    def test_missing_token_file_triggers_auth(self):
        """Missing token file should trigger initial authorization."""
        with patch("pathlib.Path.exists", side_effect=[False, True]), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("builtins.open", MagicMock()), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = SCOPES
            mock_flow.run_local_server.return_value = new_creds

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))
            assert mock_flow.run_local_server.called
            assert mock_write.called

    # Scenario 8: Successful reauthorization
    def test_successful_reauthorization(self):
        """Successful re-authorization should return new credentials."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = True
        mock_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("builtins.open", MagicMock()), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = SCOPES
            mock_flow.run_local_server.return_value = new_creds

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))
            assert creds == new_creds
            assert mock_write.called

    # Scenario 9: Failed reauthorization
    def test_failed_reauthorization_preserves_old_token(self):
        """Failed re-authorization should not overwrite the old token."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = True
        mock_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("pathlib.Path.exists", return_value=True):

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            mock_flow.run_local_server.side_effect = Exception("User cancelled")

            with pytest.raises(Exception, match="User cancelled"):
                get_gmail_credentials(Path("creds.json"), Path("token.json"))

    # Scenario 10 strengthened: Failed reauthorization with real filesystem
    def test_failed_reauthorization_preserves_token_file_contents(self, tmp_path):
        """Failed re-authorization should leave the existing token file unchanged."""
        token_path = tmp_path / "token.json"
        creds_path = tmp_path / "credentials.json"

        # Create credentials file
        creds_path.write_text('{"installed": {"client_id": "test", "client_secret": "test"}}')

        # Create existing token file with known content
        original_token_content = '{"access_token": "original_token", "refresh_token": "refresh_123", "scopes": ["https://www.googleapis.com/auth/gmail.readonly"]}'
        token_path.write_text(original_token_content)
        # Set file to 0600
        token_path.chmod(0o600)

        # Mock old credentials (read-only)
        mock_old_creds = MagicMock(spec=Credentials)
        mock_old_creds.valid = True
        mock_old_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]
        mock_old_creds.expired = False

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_old_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            mock_flow.run_local_server.side_effect = Exception("Network error")

            with pytest.raises(Exception, match="Network error"):
                get_gmail_credentials(creds_path, token_path)

            # Verify token file content is unchanged
            assert token_path.exists()
            actual_content = token_path.read_text(encoding="utf-8")
            assert actual_content == original_token_content, "Token file should be unchanged after failed re-auth"
            # Verify permissions are still 0600
            assert stat.S_IMODE(token_path.stat().st_mode) == 0o600

    # Scenario 11: Old token preserved after failed reauthorization
    def test_old_token_not_overwritten_on_failed_auth(self):
        """Failed re-authorization should not write new token file."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = True
        mock_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            mock_flow.run_local_server.side_effect = Exception("Network error")

            with pytest.raises(Exception, match="Network error"):
                get_gmail_credentials(Path("creds.json"), Path("token.json"))

            assert not mock_write.called, "Token file should not be written on failed auth"

    # Scenario 12: New token saved after successful reauthorization
    def test_new_token_saved_after_successful_reauth(self):
        """Successful re-authorization should save new token with secure permissions."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = True
        mock_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = SCOPES
            mock_flow.run_local_server.return_value = new_creds

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))

            assert mock_write.called
            # Verify it was called with the new credentials' JSON
            call_args = mock_write.call_args
            assert call_args[0][1] == new_creds.to_json.return_value or call_args[0][1] == new_creds.to_json()

    # Scenario 13: Token file permissions (integration test)
    def test_token_file_created_with_secure_permissions(self, tmp_path):
        """Integration test: token file should have 0600 permissions after successful auth."""
        token_path = tmp_path / "token.json"
        creds_path = tmp_path / "credentials.json"

        # Create dummy credentials file
        creds_path.write_text('{"installed": {"client_id": "test", "client_secret": "test"}}')

        mock_creds = MagicMock(spec=Credentials)
        mock_creds.scopes = SCOPES
        mock_creds.to_json.return_value = '{"token": "test", "scopes": ["scope1", "scope2"]}'

        with patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("pathlib.Path.exists", return_value=True):

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            mock_flow.run_local_server.return_value = mock_creds

            creds = get_gmail_credentials(creds_path, token_path)

            # Check file permissions
            assert token_path.exists()
            file_stat = token_path.stat()
            permissions = stat.S_IMODE(file_stat.st_mode)
            assert permissions == 0o600, f"Expected 0600, got {oct(permissions)}"

    # Scenario 14: Existing Gmail read-only authentication compatibility
    def test_readonly_credentials_migration_works(self):
        """Existing read-only credentials should be migrated to include compose scope."""
        # This test verifies the migration path works correctly
        mock_old_creds = MagicMock(spec=Credentials)
        mock_old_creds.valid = True
        mock_old_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]
        mock_old_creds.expired = False

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_old_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("builtins.open", MagicMock()), \
             patch("pathlib.Path.exists", return_value=True), \
             patch("email_agent.auth._write_token_file_securely") as mock_write:

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = SCOPES
            mock_flow.run_local_server.return_value = new_creds

            creds = get_gmail_credentials(Path("creds.json"), Path("token.json"))

            # Verify the flow was triggered for migration
            assert mock_flow.run_local_server.called
            # Verify new credentials have both scopes
            assert creds == new_creds
            assert mock_write.called

    # Scenario 15: Insufficient scopes error
    def test_new_credentials_insufficient_scopes_raises_error(self):
        """New credentials missing required scopes should raise RuntimeError."""
        mock_creds = MagicMock(spec=Credentials)
        mock_creds.valid = True
        mock_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]

        with patch("email_agent.auth.Credentials.from_authorized_user_file", return_value=mock_creds), \
             patch("email_agent.auth.InstalledAppFlow") as mock_flow_class, \
             patch("pathlib.Path.exists", return_value=True):

            mock_flow = mock_flow_class.from_client_secrets_file.return_value
            new_creds = MagicMock(spec=Credentials)
            new_creds.scopes = ["https://www.googleapis.com/auth/gmail.readonly"]  # Missing compose
            mock_flow.run_local_server.return_value = new_creds

            with pytest.raises(RuntimeError, match="required scopes"):
                get_gmail_credentials(Path("creds.json"), Path("token.json"))
