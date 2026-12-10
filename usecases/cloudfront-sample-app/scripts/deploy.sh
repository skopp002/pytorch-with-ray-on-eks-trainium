#!/bin/bash

# cloudfront-sample-app deployment script
# This script deploys the CloudFormation stack and uploads static files to S3
# Human-only task: agents should NOT run this script

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
INFRA_DIR="${PROJECT_ROOT}/infra"
STATIC_DIR="${PROJECT_ROOT}/src/static"
STACK_NAME="cloudfront-sample-app"
PARAMETERS_FILE="${INFRA_DIR}/parameters.json"
TEMPLATE_FILE="${INFRA_DIR}/cloudformation.yaml"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_info() {
    echo -e "${YELLOW}[INFO]${NC} $1"
}

usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Deploy the CloudFront sample application stack

Options:
  -h, --help      Show this help message
  -s, --stack     CloudFormation stack name (default: ${STACK_NAME})
  -e, --env       Environment name (default: from parameters.json)
  -d, --domain    Custom domain name for CloudFront (optional)

Examples:
  $0                    # Deploy with default parameters
  $0 -s my-stack        # Deploy with custom stack name
  $0 -e prod            # Deploy to production environment
  $0 -d example.com     # Use custom domain

EOF
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            usage
            exit 0
            ;;
        -s|--stack)
            STACK_NAME="$2"
            shift 2
            ;;
        -e|--env)
            ENV_NAME="$2"
            shift 2
            ;;
        -d|--domain)
            DOMAIN_NAME="$2"
            shift 2
            ;;
        *)
            log_error "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."

    # Check AWS CLI
    if ! command -v aws &> /dev/null; then
        log_error "AWS CLI is not installed or not in PATH"
        log_error "Please install AWS CLI: https://docs.aws.amazon.com/cli/latest/userguide/install-cliv2.html"
        exit 1
    fi

    # Check AWS credentials
    if ! aws sts get-caller-identity &> /dev/null; then
        log_error "AWS credentials not configured or invalid"
        log_error "Please configure AWS CLI with: aws configure"
        exit 1
    fi

    # Check template file exists
    if [[ ! -f "${TEMPLATE_FILE}" ]]; then
        log_error "CloudFormation template not found: ${TEMPLATE_FILE}"
        exit 1
    fi

    # Check static files exist
    if [[ ! -f "${STATIC_DIR}/index.html" ]]; then
        log_error "Static files not found in ${STATIC_DIR}"
        exit 1
    fi

    log_success "Prerequisites check passed"
}

# Validate CloudFormation template
validate_template() {
    log_info "Validating CloudFormation template..."

    if aws cloudformation validate-template --template-body "file://${TEMPLATE_FILE}" > /dev/null; then
        log_success "CloudFormation template validation passed"
    else
        log_error "CloudFormation template validation failed"
        exit 1
    fi
}

# Create or update CloudFormation stack
deploy_stack() {
    log_info "Deploying CloudFormation stack: ${STACK_NAME}"

    local parameters_args=""
    local param_entries=()

    # If no command line overrides, use parameters file if it exists
    if [[ -z "${ENV_NAME:-}" && -z "${DOMAIN_NAME:-}" ]]; then
        if [[ -f "${PARAMETERS_FILE}" ]]; then
            parameters_args="--parameters file://${PARAMETERS_FILE}"
        fi
    else
        # Build parameters from command line overrides
        if [[ -n "${ENV_NAME:-}" ]]; then
            param_entries+=("ParameterKey=EnvironmentName,ParameterValue=${ENV_NAME}")
        fi
        if [[ -n "${DOMAIN_NAME:-}" ]]; then
            param_entries+=("ParameterKey=DomainName,ParameterValue=${DOMAIN_NAME}")
        fi

        # Build single --parameters argument with all entries
        if [[ ${#param_entries[@]} -gt 0 ]]; then
            parameters_args="--parameters"
            for param in "${param_entries[@]}"; do
                parameters_args="${parameters_args} ${param}"
            done
        fi
    fi

    # Check if stack exists
    if aws cloudformation describe-stacks --stack-name "${STACK_NAME}" &> /dev/null; then
        log_info "Stack ${STACK_NAME} exists, updating..."
        aws cloudformation update-stack \
            --stack-name "${STACK_NAME}" \
            --template-body "file://${TEMPLATE_FILE}" \
            ${parameters_args} \
            --capabilities CAPABILITY_IAM CAPABILITY_NAMED_IAM

        log_info "Waiting for stack update to complete..."
        aws cloudformation wait stack-update-complete --stack-name "${STACK_NAME}"
        log_success "Stack ${STACK_NAME} updated successfully"
    else
        log_info "Stack ${STACK_NAME} does not exist, creating..."
        aws cloudformation create-stack \
            --stack-name "${STACK_NAME}" \
            --template-body "file://${TEMPLATE_FILE}" \
            ${parameters_args} \
            --capabilities CAPABILITY_IAM CAPABILITY_NAMED_IAM \
            --on-failure ROLLBACK

        log_info "Waiting for stack creation to complete..."
        aws cloudformation wait stack-create-complete --stack-name "${STACK_NAME}"
        log_success "Stack ${STACK_NAME} created successfully"
    fi
}

# Get stack outputs
get_stack_outputs() {
    log_info "Getting stack outputs..."

    local outputs
    outputs=$(aws cloudformation describe-stacks --stack-name "${STACK_NAME}" --query "Stacks[0].Outputs" --output json)

    WEBSITE_URL=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="WebsiteURL") | .OutputValue')
    API_ENDPOINT=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="ApiEndpoint") | .OutputValue')
    S3_BUCKET=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="S3BucketName") | .OutputValue')
    CLOUDFRONT_ID=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="CloudFrontDistributionId") | .OutputValue')

    if [[ -z "${S3_BUCKET}" ]]; then
        log_error "Failed to get S3 bucket name from stack outputs"
        exit 1
    fi

    log_success "Stack outputs retrieved"
}

# Upload static files to S3
upload_static_files() {
    log_info "Uploading static files to S3 bucket: ${S3_BUCKET}"

    # Upload with cache control headers
    aws s3 sync "${STATIC_DIR}/" "s3://${S3_BUCKET}/" \
        --exclude "*" \
        --include "*.html" --include "*.css" --include "*.js" \
        --cache-control "max-age=86400,public" \
        --content-type "text/html" \
        --metadata-directive REPLACE

    # Set correct content types
    aws s3 cp "s3://${S3_BUCKET}/index.html" "s3://${S3_BUCKET}/index.html" \
        --content-type "text/html" \
        --cache-control "max-age=300,public" \
        --metadata-directive REPLACE

    aws s3 cp "s3://${S3_BUCKET}/style.css" "s3://${S3_BUCKET}/style.css" \
        --content-type "text/css" \
        --cache-control "max-age=86400,public" \
        --metadata-directive REPLACE

    aws s3 cp "s3://${S3_BUCKET}/script.js" "s3://${S3_BUCKET}/script.js" \
        --content-type "application/javascript" \
        --cache-control "max-age=86400,public" \
        --metadata-directive REPLACE

    log_success "Static files uploaded to S3"
}

# Invalidate CloudFront cache (optional)
invalidate_cache() {
    log_info "Invalidating CloudFront cache for distribution: ${CLOUDFRONT_ID}"

    aws cloudfront create-invalidation \
        --distribution-id "${CLOUDFRONT_ID}" \
        --paths "/index.html" "/style.css" "/script.js" "/api/*"

    log_success "CloudFront cache invalidation initiated"
}

# Main deployment process
main() {
    log_info "Starting deployment of CloudFront sample app"
    log_info "Stack name: ${STACK_NAME}"
    log_info "Template: ${TEMPLATE_FILE}"

    check_prerequisites
    validate_template
    deploy_stack
    get_stack_outputs
    upload_static_files

    # Invalidate cache if CloudFront distribution ID is available
    if [[ -n "${CLOUDFRONT_ID}" ]]; then
        invalidate_cache
    fi

    # Print deployment summary
    cat << EOF

${GREEN}════════════════════════════════════════════════════════════════════════════════${NC}
${GREEN}                          DEPLOYMENT SUCCESSFUL!${NC}
${GREEN}════════════════════════════════════════════════════════════════════════════════${NC}

${YELLOW}Application URLs:${NC}
  Website: ${WEBSITE_URL:-"Not available"}
  API: ${API_ENDPOINT:-"Not available"}

${YELLOW}Resources:${NC}
  S3 Bucket: ${S3_BUCKET:-"Not available"}
  CloudFront Distribution ID: ${CLOUDFRONT_ID:-"Not available"}

${YELLOW}Next Steps:${NC}
  1. Open ${WEBSITE_URL:-"the CloudFront URL"} in your browser
  2. You should see "Hello from CloudFront"
  3. The page will call ${API_ENDPOINT:-"the API"} and display the response
  4. Wait 5-10 minutes for CloudFront distribution to be fully deployed

${YELLOW}To monitor deployment:${NC}
  aws cloudformation describe-stacks --stack-name ${STACK_NAME}
  aws cloudfront get-distribution --id ${CLOUDFRONT_ID}

${YELLOW}To destroy the stack when done:${NC}
  ${SCRIPT_DIR}/destroy.sh

${GREEN}════════════════════════════════════════════════════════════════════════════════${NC}
EOF
}

# Execute main function
main