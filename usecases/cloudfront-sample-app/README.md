# CloudFront Sample App

A simple web application hosted on AWS with a static frontend served from S3 behind CloudFront and a backend API using API Gateway and Lambda.

## Overview

This sample demonstrates:
- Hosting a static website in a private S3 bucket
- Serving content through CloudFront with optimal caching
- Building a serverless API with API Gateway HTTP API
- Using Python Lambda for backend logic
- Infrastructure as Code with CloudFormation
- Local testing without AWS credentials using `moto`

## What Gets Created

When deployed, the CloudFormation stack creates:

1. **S3 Bucket**: Private bucket configured for static website hosting with CloudFront Origin Access Identity access only
2. **CloudFront Distribution**: Global CDN with Origin Access Identity for secure bucket access, caching rules optimized for static assets and API responses
3. **API Gateway HTTP API**: Serverless API endpoint at `/api/hello` with CORS configured for cross-origin access
4. **Lambda Function**: Python 3.12 function that returns JSON response with message, region, and timestamp
5. **IAM Roles**: Minimal permissions for Lambda execution and CloudFront bucket access
6. **Outputs**: CloudFront URL, API Gateway endpoint, S3 bucket name, Lambda function name, and CloudFront distribution ID

## Estimated Costs

AWS Free Tier includes generous allowances for many services. Below are monthly cost estimates based on typical demo usage (100 visitors/day, 1MB transferred per visitor):

### Free Tier (First 12 months)
- **S3**: 5GB storage, 20,000 GET requests
- **CloudFront**: 1TB data transfer out, 10 million HTTP/HTTPS requests
- **Lambda**: 1 million requests, 400,000 GB-seconds compute
- **API Gateway**: 1 million HTTP API requests

### Beyond Free Tier (Example: 100 visitors/day)
| Service | Usage | Cost |
|---------|-------|------|
| **S3 Storage** | 0.5 GB (HTML/CSS/JS) | $0.0115/month |
| **S3 Requests** | 3,000 requests | $0.0015/month |
| **CloudFront Data Transfer** | 3 GB | $0.255/month |
| **CloudFront Requests** | 3,000 requests | $0.003/month |
| **Lambda** | 3,000 invocations (128MB, 100ms) | $0.0006/month |
| **API Gateway** | 3,000 requests | $0.003/month |
| **Total** | | **~$0.28/month** |

### Cost Breakdown Details
- **S3**: $0.023 per GB/month, $0.005 per 10,000 requests
- **CloudFront**: $0.085 per GB (first 10TB), $0.010 per 10,000 requests
- **Lambda**: $0.20 per 1M requests + $0.0000166667 per GB-second
- **API Gateway HTTP API**: $1.00 per 1M requests ($3.50 per 1M requests with custom domain)

**Note**: Costs are estimates only. Actual costs depend on usage, region, and AWS pricing changes. Always monitor your AWS bill.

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

All tests run without AWS credentials using `moto` to mock AWS services. This allows you to validate the infrastructure code and Lambda function locally.

### Prerequisites for Testing

Install required Python packages:
```bash
cd usecases/cloudfront-sample-app
pip install -r requirements.txt
# Additional dependency needed for CloudFormation YAML parsing:
pip install PyYAML
```

### Run All Tests
```bash
cd usecases/cloudfront-sample-app
python -m pytest -q
```

### Test Coverage
Tests use `moto` to mock AWS services:
- **S3 bucket operations**: Bucket creation, website configuration, bucket policies
- **CloudFront distributions**: Origin Access Identity, distribution configuration, caching behaviors
- **API Gateway HTTP API**: API creation, CORS configuration, routes, integrations
- **Lambda functions**: Function creation, environment variables, invocation permissions
- **IAM roles and policies**: Role creation, trust policies, permission boundaries
- **CloudFormation stack**: Template validation, resource creation, stack outputs

### Individual Test Suites
Run specific test suites:
```bash
# Lambda unit tests only
python -m pytest src/lambda/tests/ -q

# Infrastructure integration tests only
python -m pytest tests/test_infra.py -q

# Run tests with verbose output
python -m pytest -v
```

## Deployment Guide

**⚠️ IMPORTANT: Deployment and destruction scripts are HUMAN-ONLY TASKS**  
Agents should NEVER run `deploy.sh` or `destroy.sh` as they create/delete real AWS resources that incur costs. Always review the scripts and understand what they do before running them.

### Prerequisites

1. **AWS Account**: You need an active AWS account
2. **AWS CLI**: Install and configure AWS CLI with credentials
   ```bash
   # Install AWS CLI (if not already installed)
   # See: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html
   
   # Configure AWS CLI with your credentials
   aws configure
   # Enter your AWS Access Key ID, Secret Access Key, default region (e.g., us-east-1), and output format (json)
   ```
3. **IAM Permissions**: Your IAM user/role needs these permissions:
   - CloudFormation: `CreateStack`, `UpdateStack`, `DeleteStack`, `DescribeStacks`
   - S3: `CreateBucket`, `PutObject`, `PutBucketPolicy`, `PutBucketWebsite`
   - CloudFront: `CreateDistribution`, `CreateInvalidation`, `CreateCloudFrontOriginAccessIdentity`
   - Lambda: `CreateFunction`, `AddPermission`, `InvokeFunction`
   - API Gateway V2: `CreateApi`, `CreateIntegration`, `CreateRoute`, `CreateStage`
   - IAM: `CreateRole`, `AttachRolePolicy`, `CreatePolicy`
4. **Required Tools**: 
   - Bash shell (Linux/macOS/WSL or Git Bash on Windows)
   - `jq` command-line JSON processor (`apt-get install jq` or `brew install jq`)
   - Python 3.12+ (for testing only)

### Step 1: Validate CloudFormation Template

Before deploying, validate the template to catch syntax errors:
```bash
cd usecases/cloudfront-sample-app
aws cloudformation validate-template --template-body file://infra/cloudformation.yaml
```

### Step 2: Deploy the Stack

Run the deployment script:
```bash
cd usecases/cloudfront-sample-app
./scripts/deploy.sh
```

**What the script does:**
1. Validates CloudFormation template syntax
2. Creates or updates the CloudFormation stack with appropriate IAM capabilities
3. Waits for stack creation/update to complete
4. Retrieves stack outputs (CloudFront URL, API endpoint, etc.)
5. Uploads static files (HTML, CSS, JS) to the S3 bucket with proper cache headers
6. Invalidates CloudFront cache to ensure fresh content
7. Prints deployment summary with URLs and next steps

**Optional parameters:**
```bash
# Deploy with custom stack name
./scripts/deploy.sh --stack my-custom-stack-name

# Deploy with environment name (affects resource naming)
./scripts/deploy.sh --env production

# Deploy with custom domain (requires DNS configuration)
./scripts/deploy.sh --domain example.com
```

### Step 3: Test the Deployed Application

1. **Open the CloudFront URL** printed at the end of deployment
2. **Verify website loads**: You should see "Hello from CloudFront" with styling
3. **Verify API works**: The page should display a JSON response from `/api/hello` with:
   - `message: "Hello from API"`
   - `region:` Your AWS region (e.g., "us-east-1")
   - `time:` Current UTC timestamp in ISO format

**Manual API test:**
```bash
# Get the API endpoint from deployment output or stack outputs
API_URL="https://xxxxxxxxxx.execute-api.us-east-1.amazonaws.com"
curl -s "$API_URL/api/hello" | jq .
```

### Step 4: Monitor Deployment

Check stack status:
```bash
aws cloudformation describe-stacks --stack-name cloudfront-sample-app
```

Monitor CloudFront distribution status (deployment can take 5-10 minutes):
```bash
# Get distribution ID from stack outputs
aws cloudfront get-distribution --id EXXXXXXX
```

### Step 5: Destroy the Stack (When Done)

**⚠️ IMPORTANT: This permanently deletes all resources including S3 bucket contents!**

```bash
cd usecases/cloudfront-sample-app
./scripts/destroy.sh
```

The script will:
1. Ask for confirmation (type "DESTROY" then "YES")
2. Retrieve stack information
3. Empty the S3 bucket (required before deletion)
4. Delete the CloudFormation stack
5. Wait for deletion to complete
6. Print destruction summary

**Force deletion (skip confirmation):**
```bash
./scripts/destroy.sh --force
```

### Cost Monitoring

1. **Set billing alerts** in AWS Cost Explorer
2. **Monitor CloudWatch metrics** for Lambda invocations and API Gateway requests
3. **Check S3 storage usage** monthly
4. **Destroy stack when not in use** to avoid ongoing charges

## Troubleshooting

### Common Issues and Solutions

| Issue | Possible Cause | Solution |
|-------|----------------|----------|
| **Access denied errors** | Insufficient IAM permissions | Verify IAM user has all required permissions listed in Prerequisites |
| **CloudFormation fails** | Template validation error | Run `aws cloudformation validate-template` to check syntax |
| **Stack rolls back** | Resource creation failed | Check CloudFormation events in AWS Console for specific error |
| **Website not loading** | CloudFront not fully deployed | Wait 5-10 minutes, check distribution status with `aws cloudfront get-distribution` |
| **API returns 5xx error** | Lambda permissions issue | Check Lambda execution role has `logs:CreateLogGroup` permission |
| **S3 upload fails** | Bucket policy not applied | Check CloudFront Origin Access Identity was created correctly |
| **CORS errors in browser** | API Gateway CORS misconfiguration | Verify CORS settings in `infra/cloudformation.yaml` |

### Debugging Steps

1. **Check CloudFormation events**:
   ```bash
   aws cloudformation describe-stack-events --stack-name cloudfront-sample-app
   ```

2. **Check Lambda logs**:
   ```bash
   # Get Lambda function name from stack outputs
   aws lambda get-function --function-name cloudfront-sample-app-hello-dev
   
   # Check CloudWatch logs
   aws logs describe-log-groups --log-group-name /aws/lambda/cloudfront-sample-app-hello-dev
   ```

3. **Test API Gateway directly**:
   ```bash
   # Get API endpoint from stack outputs
   curl -v "https://xxxx.execute-api.us-east-1.amazonaws.com/api/hello"
   ```

4. **Check S3 bucket contents**:
   ```bash
   # Get bucket name from stack outputs
   aws s3 ls s3://cloudfront-sample-app-123456789012-dev/
   ```

## Security Notes

### Built-in Security Features
- **S3 bucket is private**: Accessible only via CloudFront Origin Access Identity (OAI)
- **CloudFront OAI**: Provides secure access to S3 without making bucket public
- **HTTPS enforcement**: CloudFront redirects HTTP to HTTPS
- **Minimal IAM permissions**: Lambda role has only basic execution permissions
- **CORS configured**: API allows cross-origin requests from any domain (wide-open for demo)
- **No authentication**: API endpoint is publicly accessible (appropriate for demo)

### Security Considerations for Production
1. **Add authentication** to API Gateway (API Keys, IAM, or Cognito)
2. **Configure WAF** (Web Application Firewall) for CloudFront
3. **Restrict CORS origins** to specific domains instead of `"*"`
4. **Use AWS Secrets Manager** for any sensitive configuration
5. **Enable CloudFront logging** and monitoring
6. **Consider using CloudFront Functions** or Lambda@Edge for additional security
7. **Implement rate limiting** on API Gateway
8. **Use custom domain with ACM certificate** instead of CloudFront default domain

### Infrastructure Security
- All resources are tagged with `Environment`, `Project`, and `Name` tags
- Lambda function uses minimum memory (128MB) and timeout (10 seconds)
- CloudFront uses PriceClass 100 (North America and Europe only)
- IAM policies follow principle of least privilege
- No hardcoded secrets in code or templates
