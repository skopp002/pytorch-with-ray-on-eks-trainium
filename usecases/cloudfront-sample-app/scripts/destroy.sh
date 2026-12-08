#!/bin/bash

# cloudfront-sample-app destruction script
# This script removes the CloudFormation stack and all created resources
# Human-only task: agents should NOT run this script

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STACK_NAME="cloudfront-sample-app"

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

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Destroy the CloudFront sample application stack

Options:
  -h, --help      Show this help message
  -s, --stack     CloudFormation stack name (default: ${STACK_NAME})
  -f, --force     Force deletion without confirmation prompt

Examples:
  $0                    # Destroy with default stack name
  $0 -s my-stack        # Destroy custom stack name
  $0 -f                 # Force deletion without confirmation

EOF
}

# Parse command line arguments
FORCE_DELETE=false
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
        -f|--force)
            FORCE_DELETE=true
            shift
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

    log_success "Prerequisites check passed"
}

# Get stack outputs before deletion (for reference)
get_stack_outputs() {
    log_info "Retrieving stack information..."

    if ! aws cloudformation describe-stacks --stack-name "${STACK_NAME}" &> /dev/null; then
        log_error "Stack ${STACK_NAME} does not exist or access denied"
        exit 1
    fi

    local outputs
    outputs=$(aws cloudformation describe-stacks --stack-name "${STACK_NAME}" --query "Stacks[0].Outputs" --output json 2>/dev/null || echo "[]")

    if [[ "${outputs}" != "[]" ]]; then
        WEBSITE_URL=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="WebsiteURL") | .OutputValue')
        API_ENDPOINT=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="ApiEndpoint") | .OutputValue')
        S3_BUCKET=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="S3BucketName") | .OutputValue')
        CLOUDFRONT_ID=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="CloudFrontDistributionId") | .OutputValue')
        LAMBDA_FUNCTION=$(echo "${outputs}" | jq -r '.[] | select(.OutputKey=="LambdaFunctionName") | .OutputValue')
    fi

    log_success "Stack information retrieved"
}

# Confirm deletion
confirm_deletion() {
    if [[ "${FORCE_DELETE}" == "true" ]]; then
        return 0
    fi

    log_warning "════════════════════════════════════════════════════════════════════════════════"
    log_warning "               DESTROY CLOUDFRONT SAMPLE APP STACK"
    log_warning "════════════════════════════════════════════════════════════════════════════════"
    echo ""
    log_warning "This will PERMANENTLY delete the following resources:"
    echo ""

    if [[ -n "${WEBSITE_URL:-}" ]]; then
        echo "  • Website: ${WEBSITE_URL}"
    fi
    if [[ -n "${API_ENDPOINT:-}" ]]; then
        echo "  • API: ${API_ENDPOINT}"
    fi
    if [[ -n "${S3_BUCKET:-}" ]]; then
        echo "  • S3 Bucket: ${S3_BUCKET}"
    fi
    if [[ -n "${CLOUDFRONT_ID:-}" ]]; then
        echo "  • CloudFront Distribution: ${CLOUDFRONT_ID}"
    fi
    if [[ -n "${LAMBDA_FUNCTION:-}" ]]; then
        echo "  • Lambda Function: ${LAMBDA_FUNCTION}"
    fi

    echo ""
    log_warning "This action CANNOT be undone!"
    echo ""
    log_warning "Type 'DESTROY' to confirm deletion (or Ctrl+C to cancel):"

    read -r -p "> " confirmation
    if [[ "${confirmation}" != "DESTROY" ]]; then
        log_error "Deletion cancelled (expected 'DESTROY', got '${confirmation}')"
        exit 1
    fi

    echo ""
    log_warning "Final confirmation: Are you SURE you want to delete stack '${STACK_NAME}'?"
    log_warning "Type 'YES' to proceed (or Ctrl+C to cancel):"

    read -r -p "> " final_confirmation
    if [[ "${final_confirmation}" != "YES" ]]; then
        log_error "Deletion cancelled (expected 'YES', got '${final_confirmation}')"
        exit 1
    fi
}

# Empty S3 bucket before deletion (required by CloudFormation)
empty_s3_bucket() {
    if [[ -z "${S3_BUCKET:-}" ]]; then
        log_info "No S3 bucket found in stack outputs"
        return 0
    fi

    log_info "Emptying S3 bucket: ${S3_BUCKET}"

    # Check if bucket exists
    if ! aws s3 ls "s3://${S3_BUCKET}" &> /dev/null; then
        log_info "S3 bucket ${S3_BUCKET} does not exist or already empty"
        return 0
    fi

    # Delete all objects and versions
    aws s3 rm "s3://${S3_BUCKET}" --recursive --quiet || true

    # If versioning is enabled, delete all versions
    local versioning_status
    versioning_status=$(aws s3api get-bucket-versioning --bucket "${S3_BUCKET}" --query "Status" --output text 2>/dev/null || echo "Disabled")

    if [[ "${versioning_status}" == "Enabled" ]]; then
        log_info "Deleting all versions from versioned bucket..."
        local versions
        versions=$(aws s3api list-object-versions --bucket "${S3_BUCKET}" --query='{Objects: Versions[].{Key:Key,VersionId:VersionId}}' 2>/dev/null || echo "{}")

        if [[ "${versions}" != "{}" ]] && [[ "${versions}" != "null" ]]; then
            echo "${versions}" | jq -r '.Objects[] | "\(.Key) \(.VersionId)"' | while read -r key version; do
                aws s3api delete-object --bucket "${S3_BUCKET}" --key "${key}" --version-id "${version}" --quiet || true
            done
        fi
    fi

    log_success "S3 bucket emptied"
}

# Delete CloudFormation stack
delete_stack() {
    log_info "Deleting CloudFormation stack: ${STACK_NAME}"

    # Check if stack exists
    if ! aws cloudformation describe-stacks --stack-name "${STACK_NAME}" &> /dev/null; then
        log_error "Stack ${STACK_NAME} does not exist"
        exit 1
    fi

    # Delete stack
    aws cloudformation delete-stack --stack-name "${STACK_NAME}"

    log_info "Waiting for stack deletion to complete..."

    # Wait for deletion with timeout (10 minutes)
    local timeout=600
    local start_time=$(date +%s)

    while true; do
        if ! aws cloudformation describe-stacks --stack-name "${STACK_NAME}" &> /dev/null; then
            break
        fi

        local current_time=$(date +%s)
        local elapsed=$((current_time - start_time))

        if [[ ${elapsed} -ge ${timeout} ]]; then
            log_error "Stack deletion timeout after ${timeout} seconds"
            log_error "Check AWS Console for details: https://console.aws.amazon.com/cloudformation"
            exit 1
        fi

        echo -n "."
        sleep 10
    done

    echo ""
    log_success "Stack ${STACK_NAME} deleted successfully"
}

# Main destruction process
main() {
    log_info "Starting destruction of CloudFront sample app"
    log_info "Stack name: ${STACK_NAME}"

    check_prerequisites
    get_stack_outputs
    confirm_deletion
    empty_s3_bucket
    delete_stack

    # Print destruction summary
    cat << EOF

${GREEN}════════════════════════════════════════════════════════════════════════════════${NC}
${GREEN}                          STACK DESTRUCTION COMPLETE!${NC}
${GREEN}════════════════════════════════════════════════════════════════════════════════${NC}

${YELLOW}Deleted Resources:${NC}
$( [[ -n "${WEBSITE_URL:-}" ]] && echo "  • Website: ${WEBSITE_URL}" )
$( [[ -n "${API_ENDPOINT:-}" ]] && echo "  • API: ${API_ENDPOINT}" )
$( [[ -n "${S3_BUCKET:-}" ]] && echo "  • S3 Bucket: ${S3_BUCKET}" )
$( [[ -n "${CLOUDFRONT_ID:-}" ]] && echo "  • CloudFront Distribution: ${CLOUDFRONT_ID}" )
$( [[ -n "${LAMBDA_FUNCTION:-}" ]] && echo "  • Lambda Function: ${LAMBDA_FUNCTION}" )

${YELLOW}Note:${NC}
  • Some resources may take a few minutes to fully disappear from AWS Console
  • CloudFront distributions can take up to 15 minutes to be fully removed
  • Check for any remaining resources in:
      - S3 Console: https://s3.console.aws.amazon.com/s3
      - CloudFront Console: https://console.aws.amazon.com/cloudfront
      - Lambda Console: https://console.aws.amazon.com/lambda
      - API Gateway Console: https://console.aws.amazon.com/apigateway

${YELLOW}Billing:${NC}
  • AWS billing for deleted resources will stop immediately
  • You may see charges for partial hours of usage

${GREEN}════════════════════════════════════════════════════════════════════════════════${NC}
EOF
}

# Execute main function
main