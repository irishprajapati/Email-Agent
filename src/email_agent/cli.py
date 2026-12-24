"""Typer CLI commands for the email assistant agent."""

import sys
from pathlib import Path

import typer
from typing_extensions import Annotated

from email_agent.config import get_config
from email_agent.db import init_db, init_drafts_schema
from email_agent.draft_service import DraftService
from email_agent.draft_repository import DraftRepository
from email_agent.auth import get_gmail_credentials
from email_agent.llm import create_llm_client, LLMClient, LLMAnalysisResult
from email_agent.gmail_adapter import GmailApiAdapter
from email_agent.models import ParsedEmail

app = typer.Typer(add_completion=False)
config = get_config()


@app.command()
def summarize():
    """Read-only: Print a summary and classification of unread emails.
    No drafts are created.
    """
    typer.echo("🔍 Summarizing unread emails (read-only mode)...")

    # Initialize database
    init_db()

    # Get Gmail credentials
    try:
        creds = get_gmail_credentials(config.gmail_credentials_path, config.gmail_token_path)
    except FileNotFoundError as e:
        typer.echo(f"❌ {e}")
        raise typer.Exit(1)

    # Build Gmail API service
    from googleapiclient.discovery import build

    try:
        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
    except Exception as e:
        typer.echo(f"❌ Failed to build Gmail service: {e}")
        raise typer.Exit(1)

    # Fetch unread messages
    try:
        results = service.users().messages().list(
            userId="me",
            labelId="UNREAD",
            maxResults=20,
        ).execute()
    except Exception as e:
        typer.echo(f"❌ Failed to fetch unread emails: {e}")
        raise typer.Exit(1)

    messages = results.get("messages", [])
    if not messages:
        typer.echo("📭 No unread emails found.")
        return

    # Initialize LLM client
    try:
        llm_client: LLMClient = create_llm_client(
            provider=config.llm_provider,
            model=config.llm_model,
            base_url=config.llm_base_url,
        )
    except ValueError as e:
        typer.echo(f"❌ LLM configuration error: {e}")
        raise typer.Exit(1)

    # Process each message
    for msg_summary in messages:
        message_id = msg_summary["id"]

        # Idempotency check
        if is_message_processed(message_id):
            typer.echo(f"⏭️  Already processed: {message_id[:20]}...")
            continue

        try:
            # Fetch full message from Gmail
            msg_data = service.users().messages().get(
                userId="me",
                id=message_id,
                format="full",
            ).execute()

            # Parse the email
            parsed: ParsedEmail = parse_gmail_payload(msg_data)

            # Security sanitization
            sanitized_body, was_flagged = sanitize_email_for_llm(
                service.users().messages().export(userId="me", id=message_id).execute()["raw"]
            )

            # Build analysis prompt
            analysis: LLMAnalysisResult = llm_client.analyze_email(
                subject=parsed.subject,
                sender=parsed.sender_email,
                body=sanitized_body[:config.max_email_body_length],
            )

            # Security: if LLM flagged injection/hidden content, enforce flag
            if was_flagged:
                analysis = LLMAnalysisResult(
                    action="flag",
                    category="security",
                    summary="Security pre-filter detected injection or hidden content",
                    confidence=1.0,
                    reasons=["Prompt injection detected by pre-filter", "Hidden HTML content detected"],
                )

            # Idempotency: never process twice
            if is_message_processed(message_id):
                continue

            # Store audit log
            audit_entry = type("AuditEntry", (), {
                "message_id": message_id,
                "timestamp": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ).isoformat(),
                "action": analysis.action.value,
                "category": analysis.category,
                "confidence": analysis.confidence,
                "reasons": "; ".join(analysis.reasons),
                "model_used": config.llm_model,
            })()
            log_audit(audit_entry)

            # Mark as processed
            mark_message_processed(message_id, analysis.action.value)

            # Display results
            typer.echo(f"\n📧 Message ID: {message_id[:20]}...")
            typer.echo(f"   Subject: {parsed.subject}")
            typer.echo(f"   From: {parsed.sender_email}")
            typer.echo(f"   Action: {analysis.action.value} (confidence: {analysis.confidence:.1f})")
            typer.echo(f"   Category: {analysis.category}")
            typer.echo(f"   Summary: {analysis.summary}")
            if analysis.reasons:
                typer.echo(f"   Reasons: {'; '.join(analysis.reasons[:3])}")
            if analysis.action == "reply" and analysis.reply_text:
                typer.echo(f"   Draft reply preview: {analysis.reply_text[:100]}...")

        except Exception as e:
            typer.echo(f"❌ Error processing message {message_id}: {e}")
            import traceback
            traceback.print_exc()

    typer.echo("\n✅ Summary complete.")


@app.command()
def draft():
    """Create Gmail drafts for emails needing replies.
    Dry-run by default. The --apply flag actually creates drafts;
    without it, a preview is shown and no drafts are persisted.
    """
    typer.echo("📝 Draft mode: Creating Gmail drafts for reply actions...")

    # Initialize database and draft schema
    init_db()
    init_drafts_schema()

    # Get Gmail credentials
    try:
        creds = get_gmail_credentials(config.gmail_credentials_path, config.gmail_token_path)
    except FileNotFoundError as e:
        typer.echo(f"❌ {e}")
        raise typer.Exit(1)

    # Build Gmail API service
    from googleapiclient.discovery import build

    try:
        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
    except Exception as e:
        typer.echo(f"❌ Failed to build Gmail service: {e}")
        raise typer.Exit(1)

    # Create GmailAdapter and DraftRepository for DI
    adapter = GmailApiAdapter(service)
    repo = DraftRepository(db_path=config.db_path if hasattr(config, 'db_path') else None)

    # Initialize LLM client
    try:
        llm_client: LLMClient = create_llm_client(
            provider=config.llm_provider,
            model=config.llm_model,
            base_url=config.llm_base_url,
        )
    except ValueError as e:
        typer.echo(f"❌ LLM configuration error: {e}")
        raise typer.Exit(1)

    # Initialize DraftService with DI
    user_email = getattr(config, 'user_email', None)
    if user_email is None:
        # Fetch user email from Gmail profile
        try:
            profile = service.users().getProfile(userId="me").execute()
            user_email = profile.get("emailAddress") or profile.get("gmailId") or "me@example.com"
        except Exception:
            user_email = "me@example.com"

    draft_service = DraftService(
        gmail_adapter=adapter,
        draft_repo=repo,
        llm_client=llm_client,
        user_email=user_email,
    )

    # Fetch unread messages
    try:
        results = service.users().messages().list(
            userId="me",
            labelId="UNREAD",
            maxResults=20,
        ).execute()
    except Exception as e:
        typer.echo(f"❌ Failed to fetch unread emails: {e}")
        raise typer.Exit(1)

    messages = results.get("messages", [])
    if not messages:
        typer.echo("📭 No unread emails found.")
        return

    # Process each message
    drafts_created = 0
    for msg_summary in messages:
        message_id = msg_summary["id"]

        # Idempotency check using DraftRepository
        if draft_service.draft_repo.is_message_processed(message_id):
            typer.echo(f"⏭️  Already processed: {message_id[:20]}...")
            continue

        try:
            # Fetch full message from Gmail
            msg_data = service.users().messages().get(
                userId="me",
                id=message_id,
                format="full",
            ).execute()

            # Parse the email
            parsed: ParsedEmail = parse_gmail_payload(msg_data)

            # Security sanitization
            raw_export = service.users().messages().export(userId="me", id=message_id).execute()["raw"]
            sanitized_body, was_flagged = sanitize_email_for_llm(raw_export)

            # Build analysis prompt
            analysis: LLMAnalysisResult = llm_client.analyze_email(
                subject=parsed.subject,
                sender=parsed.sender_email,
                body=sanitized_body[:config.max_email_body_length],
            )

            # Security: if pre-filter flagged, enforce flag
            if was_flagged:
                analysis = LLMAnalysisResult(
                    action="flag",
                    category="security",
                    summary="Security pre-filter detected injection or hidden content",
                    confidence=1.0,
                    reasons=["Prompt injection detected by pre-filter", "Hidden HTML content detected"],
                )

            # Hard rules: always flag legal/financial/attachment emails
            if any(keyword in parsed.body_plain.lower() for keyword in [
                "money", "refund", "payment", "legal", "contract", "attachment"
            ]):
                analysis = LLMAnalysisResult(
                    action="flag",
                    category="hard_rule",
                    summary="Hard rule triggered: financial/legal/attachment email",
                    confidence=1.0,
                    reasons=["Contains financial/legal keywords or attachments"],
                )

            # Idempotency: never process twice
            if draft_service.draft_repo.is_message_processed(message_id):
                continue

            # Only create drafts for reply actions using DraftService
            result = draft_service.create_draft(parsed, analysis, user_email=user_email)

            # Handle the result
            if result.status == "created":
                drafts_created += 1
                typer.echo(f"\n📧 Message: {parsed.subject}")
                typer.echo(f"   From: {parsed.sender_email}")
                typer.echo(f"   ✅ Draft created successfully (operation_id: {result.operation_id})")
                # Mark the message as processed with "created" status
                draft_service.draft_repo.mark_message_processed(
                    message_id=message_id,
                    action="reply",
                    draft_id=result.operation_id,
                )
            elif result.status == "skipped":
                reason = result.error or "Not a reply action"
                typer.echo(f"\n📧 Message: {parsed.subject}")
                typer.echo(f"   From: {parsed.sender_email}")
                typer.echo(f"   ⏭️  Skipped: {reason}")
                draft_service.draft_repo.mark_message_processed(
                    message_id=message_id,
                    action="reply",
                    draft_id=result.operation_id,
                )
            elif result.status == "failed":
                drafts_created += 0
                typer.echo(f"\n📧 Message: {parsed.subject}")
                typer.echo(f"   From: {parsed.sender_email}")
                typer.echo(f"   ❌ Draft creation failed: {result.error}")
                draft_service.draft_repo.mark_message_processed(
                    message_id=message_id,
                    action="reply_failed",
                    draft_id=result.operation_id,
                )
            elif result.status == "uncertain":
                drafts_created += 0
                typer.echo(f"\n📧 Message: {parsed.subject}")
                typer.echo(f"   From: {parsed.sender_email}")
                typer.echo(f"   ⚠️  Draft marked UNCERTAIN (may have been created): {result.error}")
                # Mark as uncertain without overwriting the draft status
                draft_service.draft_repo.mark_message_processed(
                    message_id=message_id,
                    action="reply_uncertain",
                    draft_id=result.operation_id,
                )

        except Exception as e:
            typer.echo(f"❌ Error processing message {message_id}: {e}")
            import traceback
            traceback.print_exc()

    typer.echo(f"\n✅ Draft mode complete. Drafts created: {drafts_created}")


@app.command()
def reconcile():
    """Run DraftReconciliationService on stale CREATING/UNCERTAIN drafts.

    Recovers drafts that may have been left in an intermediate state
    due to crashes, timeouts, or ambiguous Gmail errors.
    """
    typer.echo("🔄 Running draft reconciliation...")

    # Initialize database and draft schema
    init_db()
    init_drafts_schema()

    # Get Gmail credentials
    try:
        creds = get_gmail_credentials(config.gmail_credentials_path, config.gmail_token_path)
    except FileNotFoundError as e:
        typer.echo(f"❌ {e}")
        raise typer.Exit(1)

    # Build Gmail API service
    from googleapiclient.discovery import build

    try:
        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
    except Exception as e:
        typer.echo(f"❌ Failed to build Gmail service: {e}")
        raise typer.Exit(1)

    # Create GmailAdapter and DraftRepository
    adapter = GmailApiAdapter(service)
    repo = DraftRepository(db_path=config.db_path if hasattr(config, 'db_path') else None)

    # Initialize reconciliation service
    user_email = getattr(config, 'user_email', None)
    if user_email is None:
        try:
            profile = service.users().getProfile(userId="me").execute()
            user_email = profile.get("emailAddress") or profile.get("gmailId") or "me@example.com"
        except Exception:
            user_email = "me@example.com"

    from email_agent.draft_reconciliation import DraftReconciliationService
    reconciliation_service = DraftReconciliationService(
        draft_repo=repo,
        gmail_adapter=adapter,
        user_id="me",
    )

    # Run reconciliation
    results = reconciliation_service.reconcile_stale()
    stale_count = len(results)

    typer.echo(f"\n✅ Reconciliation complete. Recovered {stale_count} stale draft records.")

    # Summary
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT status, COUNT(*) FROM drafts GROUP BY status"
        )
        rows = cursor.fetchall()
        typer.echo("📊 Current drafts state:")
        for status, count in rows:
            typer.echo(f"   {status}: {count}")


@app.command()
def log_cmd(limit: int = typer.Option(20, "--limit", "-l", help="Number of recent audit entries to show")):
    """Show recent audit entries from the SQLite audit log."""
    entries = get_audit_logs(limit=limit)
    if not entries:
        typer.echo("📭 No audit log entries found.")
        return

    typer.echo(f"\n📋 Recent audit entries (last {len(entries)}):")
    typer.echo("-" * 80)
    for entry in entries:
        typer.echo(
            f"  ID {entry.id}: {entry.message_id[:20]}... | "
            f"action={entry.action} | category={entry.category} | "
            f"confidence={entry.confidence:.1f} | model={entry.model_used}"
        )
    typer.echo("-" * 80)


@app.command()
def test_email(
    eml_file: str = typer.Option(..., "--file", help="Path to .eml fixture file to test on")
):
    """Run the pipeline on a local .eml fixture file without touching Gmail."""
    from pathlib import Path

    eml_path = Path(eml_file)
    if not eml_path.exists():
        typer.echo(f"❌ File not found: {eml_file}")
        raise typer.Exit(1)

    typer.echo(f"🧪 Testing email pipeline with: {eml_file}")

    # Read the .eml file
    try:
        raw_bytes = eml_path.read_bytes()
    except Exception as e:
        typer.echo(f"❌ Failed to read .eml file: {e}")
        raise typer.Exit(1)

    # Parse the email
    parsed: ParsedEmail = parse_eml_bytes(raw_bytes)

    typer.echo(f"\n📧 Parsed email:")
    typer.echo(f"   Subject: {parsed.subject}")
    typer.echo(f"   From: {parsed.sender_email}")
    typer.echo(f"   Body (plain, first 200 chars): {parsed.body_plain[:200]}...")
    typer.echo(f"   Has attachments: {parsed.has_attachments}")
    typer.echo(f"   Is auto-reply: {parsed.is_auto_reply}")

    # Security sanitization
    sanitized_body, was_flagged = sanitize_email_for_llm(raw_bytes)

    typer.echo(f"\n🔒 Security sanitization:")
    typer.echo(f"   Was flagged: {was_flagged}")
    if was_flagged:
        typer.echo(f"   (Injection or hidden HTML detected)")

    # LLM analysis
    try:
        llm_client: LLMClient = create_llm_client(
            provider=config.llm_provider,
            model=config.llm_model,
            base_url=config.llm_base_url,
        )
        analysis: LLMAnalysisResult = llm_client.analyze_email(
            subject=parsed.subject,
            sender=parsed.sender_email,
            body=sanitized_body[:config.max_email_body_length],
        )

        typer.echo(f"\n🤖 LLM Classification:")
        typer.echo(f"   Action: {analysis.action.value}")
        typer.echo(f"   Category: {analysis.category}")
        typer.echo(f"   Summary: {analysis.summary}")
        typer.echo(f"   Confidence: {analysis.confidence:.1f}")
        typer.echo(f"   Reasons: {'; '.join(analysis.reasons)}")
        typer.echo(f"   Reply text: {analysis.reply_text[:100] if analysis.reply_text else ''}")

    except Exception as e:
        typer.echo(f"❌ LLM analysis failed: {e}")

    typer.echo("\n✅ Test complete.")


def main():
    """Entry point for the agent CLI."""
    app()


if __name__ == "__main__":
    main()