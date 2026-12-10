# Rules for Coding Agents - CloudFront Sample App

## Project Layout

```
cloudfront-sample-app/
├── infra/                    # Infrastructure code
│   ├── cloudformation.yaml   # Main CloudFormation template
│   └── parameters.json       # Optional parameters for CFN stack
├── src/
│   ├── static/              # Static website files
│   │   ├── index.html
│   │   ├── style.css
│   │   └── script.js
│   └── lambda/              # Lambda function code
│       ├── app.py           # Main Lambda handler
│       ├── requirements.txt # Lambda dependencies
│       └── tests/           # Lambda unit tests
├── scripts/
│   ├── deploy.sh           # Deployment script
│   └── destroy.sh          # Destruction script
└── tests/                  # Integration tests
    └── test_infra.py       # Infrastructure tests with moto
```

## Key Components

1. **Static Website**: Simple HTML page with "Hello from CloudFront" and JavaScript that calls `/api/hello`
2. **API**: API Gateway HTTP API with Python Lambda backend returning JSON:
   ```json
   {
     "message": "Hello from API",
     "region": "us-east-1",
     "time": "2026-12-08T10:30:00Z"
   }
   ```
3. **Infrastructure**: CloudFormation template that creates:
   - S3 bucket (private, with website configuration)
   - CloudFront distribution (origin access identity, caching rules)
   - API Gateway HTTP API
   - Lambda function (Python runtime)
   - IAM roles and permissions
4. **Scripts**: Deploy prints CloudFront URL; destroy removes all resources

## Conventions

- Use Python 3.12 for Lambda runtime
- Keep Lambda dependencies minimal (boto3 only)
- Static assets should be minimal (HTML, CSS, JS)
- CloudFormation template should be well-commented
- All resources should include appropriate tags

## Testing Offline

Run tests without AWS credentials:
```bash
cd usecases/cloudfront-sample-app
python -m pytest -q
```

Tests should use `moto` to mock AWS services:
- Mock S3 for bucket operations
- Mock CloudFront for distribution testing
- Mock API Gateway and Lambda for API testing
- Ensure no real AWS calls are made

## Human-Only Tasks

Agents should **NOT**:
- Deploy to AWS (creates billable resources)
- Run deploy/destroy scripts that call AWS CLI
- Modify live infrastructure
- Create or use AWS credentials

All infrastructure code should be tested offline with mocks. Deployment is manual via the provided scripts.

## Validation Checklist

Before submitting:
1. All tests pass offline with `pytest`
2. CloudFormation template validates with `aws cloudformation validate-template`
3. Lambda code works locally with test events
4. Static site loads correctly in local browser
5. API responds with correct JSON format locally
