from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors

from src.llm_client import LLMClient


def make_response():

    return SimpleNamespace(
        text="Simulated successful answer [S1].",
        usage_metadata=None,
        candidates=[]
    )


def make_error(code):

    return errors.APIError(
        code,
        {
            "error": {
                "code": code,
                "message": "Simulated API error",
                "status": "UNAVAILABLE"
            }
        }
    )


def make_client():

    client = LLMClient.__new__(LLMClient)

    client.model_name = "test-model"
    client.client = MagicMock()

    return client


@patch("src.llm_client.time.sleep")
def run_tests(mock_sleep):

    print("--- API RETRY TESTS ---")

    client = make_client()

    client.client.models.generate_content.return_value = (
        make_response()
    )

    result = client.generate("System", "Question")

    assert result["attempts"] == 1
    assert result["retry_count"] == 0

    print("Test 1: Immediate success - PASS")

    client = make_client()

    client.client.models.generate_content.side_effect = [
        make_error(503),
        make_response()
    ]

    result = client.generate("System", "Question")

    assert result["attempts"] == 2
    assert result["retry_count"] == 1

    print("Test 2: Recovery after 503 - PASS")

    client = make_client()

    client.client.models.generate_content.side_effect = [
        make_error(503),
        make_error(503),
        make_response()
    ]

    result = client.generate("System", "Question")

    assert result["attempts"] == 3
    assert result["retry_count"] == 2

    print("Test 3: Multiple temporary failures - PASS")

    client = make_client()

    client.client.models.generate_content.side_effect = (
        make_error(400)
    )

    try:

        client.generate("System", "Question")

    except errors.APIError:

        assert (
            client.client.models.generate_content.call_count
            == 1
        )

        print("Test 4: Permanent error not retried - PASS")

    else:

        raise AssertionError("Expected API error.")

    client = make_client()

    client.client.models.generate_content.side_effect = (
        make_error(503)
    )

    try:

        client.generate("System", "Question")

    except errors.APIError:

        assert (
            client.client.models.generate_content.call_count
            == 4
        )

        print("Test 5: Maximum retry limit - PASS")

    else:

        raise AssertionError("Expected API error.")

    print("\nTests passed: 5/5")
    print("Actual API requests: 0")
    print("All retry tests passed.")


if __name__ == "__main__":
    run_tests()
