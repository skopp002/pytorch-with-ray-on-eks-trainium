import json
import datetime
import os


def lambda_handler(event, context):
    """
    Lambda function handler that returns a JSON response with message, region, and timestamp.

    Args:
        event (dict): AWS Lambda event data
        context (object): AWS Lambda context object

    Returns:
        dict: Response containing message, region, and timestamp
    """
    # Create ISO formatted timestamp with Z suffix (e.g., "2026-12-08T10:30:00Z")
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')

    # Build response
    response = {
        "message": "Hello from API",
        "region": os.environ.get('AWS_REGION', 'us-east-1'),
        "time": timestamp
    }

    return {
        "statusCode": 200,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",  # Enable CORS for CloudFront
            "Access-Control-Allow-Methods": "GET, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type"
        },
        "body": json.dumps(response)
    }