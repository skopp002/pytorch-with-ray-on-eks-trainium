import json
import datetime
import pytest
from unittest.mock import Mock
import sys
import os
import re

# Add parent directory to path to import app module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app import lambda_handler


class TestLambdaHandler:
    """Test suite for the Lambda handler function."""

    def test_lambda_handler_returns_correct_structure(self):
        """Test that lambda_handler returns correct JSON structure."""
        # Create mock context
        mock_context = Mock()
        mock_context.function_name = "test-function"
        mock_context.memory_limit_in_mb = "128"

        # Mock event (API Gateway event)
        mock_event = {
            "httpMethod": "GET",
            "path": "/api/hello"
        }

        # Call lambda_handler
        response = lambda_handler(mock_event, mock_context)

        # Assert response structure
        assert "statusCode" in response
        assert response["statusCode"] == 200

        assert "headers" in response
        assert response["headers"]["Content-Type"] == "application/json"
        assert response["headers"]["Access-Control-Allow-Origin"] == "*"

        assert "body" in response

        # Parse body JSON
        body = json.loads(response["body"])

        # Assert body structure
        assert "message" in body
        assert body["message"] == "Hello from API"

        assert "region" in body
        assert body["region"] == "us-east-1"

        assert "time" in body

    def test_lambda_handler_returns_valid_iso_timestamp(self):
        """Test that the timestamp in the response is a valid ISO format."""
        # Create mock context
        mock_context = Mock()
        mock_context.function_name = "test-function"

        # Mock event
        mock_event = {
            "httpMethod": "GET",
            "path": "/api/hello"
        }

        # Call lambda_handler
        response = lambda_handler(mock_event, mock_context)
        body = json.loads(response["body"])

        # Verify timestamp is valid ISO format with Z suffix
        timestamp = body["time"]

        # Should end with Z (UTC timezone designator)
        assert timestamp.endswith('Z'), f"Timestamp should end with 'Z', got: {timestamp}"

        # Remove Z and parse as datetime
        datetime_part = timestamp[:-1]
        parsed_time = datetime.datetime.fromisoformat(datetime_part)

        # Verify it's a datetime object
        assert isinstance(parsed_time, datetime.datetime)

        # Verify format is YYYY-MM-DDTHH:MM:SS
        # Basic pattern check
        pattern = r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$'
        assert re.match(pattern, datetime_part), f"Timestamp doesn't match expected pattern: {datetime_part}"

    def test_lambda_handler_with_minimal_event(self):
        """Test that lambda_handler works with minimal event data."""
        # Create mock context
        mock_context = Mock()
        mock_context.function_name = "test-function"

        # Minimal event
        mock_event = {}

        # Call lambda_handler
        response = lambda_handler(mock_event, mock_context)

        # Should still return valid response
        assert response["statusCode"] == 200

        body = json.loads(response["body"])
        assert body["message"] == "Hello from API"
        assert body["region"] == "us-east-1"
        assert "time" in body

    def test_lambda_handler_cors_headers(self):
        """Test that CORS headers are properly set."""
        # Create mock context
        mock_context = Mock()

        # Mock event
        mock_event = {
            "httpMethod": "GET",
            "path": "/api/hello"
        }

        # Call lambda_handler
        response = lambda_handler(mock_event, mock_context)

        headers = response["headers"]

        # Check CORS headers
        assert headers["Access-Control-Allow-Origin"] == "*"
        assert headers["Access-Control-Allow-Methods"] == "GET, OPTIONS"
        assert headers["Access-Control-Allow-Headers"] == "Content-Type"