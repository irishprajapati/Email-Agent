import pytest
from email_agent.models import LLMAnalysisResult
from email_agent.llm import MockLLMClient

def test_mock_llm_valid_json():
    result = LLMAnalysisResult(
        action="reply",
        category="direct_question",
        summary="Test summary",
        reply_text="Test reply",
        confidence=0.9,
        reasons=["Reason 1"]
    )
    client = MockLLMClient(result)
    analysis = client.analyze_email("Sub", "Sender", "Body")
    assert analysis.action == "reply"
    assert analysis.category == "direct_question"

def test_llm_analysis_result_schema_enforcement():
    # Validates Pydantic schema rejection of extra fields or bad types
    with pytest.raises(Exception):
        LLMAnalysisResult(
            action="invalid_action", # Not reply/ignore/flag
            category="direct_question",
            summary="Sum",
            confidence=1.5, # > 1.0
            reasons=[]
        )
