# CloudFront Sample App

A simple web application hosted on AWS with a static frontend served from S3 behind CloudFront and a backend API using API Gateway and Lambda.

## Overview

This sample demonstrates:
- Hosting a static website in a private S3 bucket
- Serving content through CloudFront with optimal caching
- Building a serverless API with API Gateway HTTP API
- Using Python Lambda for backend logic
- Infrastructure as Code with CloudFormation
- Local testing without AWS credentials

## What Gets Created

When deployed, the CloudFormation stack creates:

1. **S3 Bucket**: Private bucket configured for static website hosting
2. **CloudFront Distribution**: CDN with Origin Access Identity for secure bucket access
3. **API Gateway HTTP API**: Serverless API endpoint at `/api/hello`
4. **Lambda Function**: Python 3.12 function that returns JSON response
5. **IAM Roles**: Necessary permissions for Lambda and CloudFront
6. **Outputs**: CloudFront URL and API Gateway endpoint

## Estimated Costs

Monthly estimates (assuming minimal usage):
- **S3**: ~$0.023 per GB stored + $0.005 per 10,000 requests
- **CloudFront**: ~$0.085 per GB transferred + $0.010 per 10,000 requests
- **Lambda**: Free tier includes 1M requests/month
- **API Gateway**: $1.00 per 1M API calls (HTTP API pricing)

**Total**: ~$1-5/month for low-traffic demo

## Project Structure

```
cloudfront-sample-app/
├── infra/                    # Infrastructure code
│   ├── cloudformation.yaml   # Main CloudFormation template
│   └── parameters.json       # Optional stack parameters
├── src/
│   ├── static/              # Static website files
│   │   ├── index.html       # "Hello from CloudFront" page
│   │   ├── style.css        # Minimal styling
│   │   └── script.js        # Calls /api/hello
│   └── lambda/              # Lambda function
│       ├── app.py           # Handler returning region/time
│       ├── requirements.txt # Lambda dependencies
│       └── tests/           # Unit tests
├── scripts/
│   ├── deploy.sh           # Deploy stack, print URL
│   └── destroy.sh          # Remove stack
└── tests/                  # Integration tests
    └── test_infra.py       # Mock AWS tests
```

## Testing Offline

Run tests without AWS credentials:
```bash
cd usecases/cloudfront-sample-app
python -m pytest -q
```

Tests use `moto` to mock AWS services:
- S3 bucket operations
- CloudFront distributions
- API Gateway and Lambda
- IAM roles and policies

## Deployment Guide

### Prerequisites
- AWS CLI configured with credentials
- Appropriate IAM permissions
- Python 3.12+ for testing

### Deploy Stack
```bash
./scripts/deploy.sh
```
The script:
1. Validates CloudFormation template
2. Creates or updates the stack
3. Uploads static assets to S3
4. Prints the CloudFront URL

### Test Application
1. Open the CloudFront URL in browser
2. See "Hello from CloudFront" message
3. Page should display API response with region and time

### Destroy Stack
```bash
./scripts/destroy.sh
```
Removes all created resources to avoid ongoing charges.

## Manual Testing

Test Lambda locally:
```bash
python -m pytest src/lambda/tests/
```

Test infrastructure locally:
```bash
python -m pytest tests/test_infra.py
```

Validate CloudFormation:
```bash
aws cloudformation validate-template --template-body file://infra/cloudformation.yaml
```

## Troubleshooting

- **Access denied**: Check IAM permissions for CloudFormation, S3, CloudFront, Lambda, API Gateway
- **CloudFormation fails**: Check error details in AWS Console
- **Website not loading**: Wait for CloudFront distribution deployment (5-10 minutes)
- **API not responding**: Check Lambda execution role permissions

## Security Notes

- S3 bucket is private (accessible only via CloudFront OAI)
- API Gateway has no authentication for demo purposes
- Lambda has minimal IAM permissions
- Consider adding WAF for production use
