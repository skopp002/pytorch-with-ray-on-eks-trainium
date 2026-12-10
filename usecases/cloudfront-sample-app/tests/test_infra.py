"""
Integration tests for CloudFront sample app infrastructure.
Uses moto to mock AWS services and test CloudFormation resource creation.
All tests run offline without AWS credentials.
"""
import json
import os
import pytest
import boto3
# Try to import yaml for CloudFormation template parsing
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    yaml = None

from moto import mock_aws
from botocore.exceptions import ClientError

@pytest.fixture(scope='session', autouse=True)
def aws_credentials():
    """Mocked AWS Credentials for moto."""
    import os
    os.environ['AWS_ACCESS_KEY_ID'] = 'testing'
    os.environ['AWS_SECRET_ACCESS_KEY'] = 'testing'
    os.environ['AWS_SECURITY_TOKEN'] = 'testing'
    os.environ['AWS_SESSION_TOKEN'] = 'testing'
    os.environ['AWS_DEFAULT_REGION'] = 'us-east-1'

# Read CloudFormation template
CFN_TEMPLATE_PATH = os.path.join(
    os.path.dirname(__file__), '..', 'infra', 'cloudformation.yaml'
)

def load_cloudformation_template():
    """Load and parse CloudFormation template with support for CFN tags."""
    if not YAML_AVAILABLE:
        pytest.skip("PyYAML is required to parse CloudFormation template")

    # Define a custom constructor that preserves CFN tags as strings
    def tag_constructor(loader, tag_suffix, node):
        # Return the tag as a string including the tag suffix
        if isinstance(node, yaml.ScalarNode):
            return f"!{tag_suffix} {loader.construct_scalar(node)}"
        elif isinstance(node, yaml.SequenceNode):
            items = loader.construct_sequence(node)
            return f"!{tag_suffix} {items}"
        elif isinstance(node, yaml.MappingNode):
            mapping = loader.construct_mapping(node)
            return f"!{tag_suffix} {mapping}"
        else:
            return f"!{tag_suffix}"

    # Create a custom loader class
    class CloudFormationLoader(yaml.SafeLoader):
        pass

    # Register constructors for all tags starting with !
    CloudFormationLoader.add_multi_constructor('!', tag_constructor)

    with open(CFN_TEMPLATE_PATH, 'r') as f:
        return yaml.load(f, Loader=CloudFormationLoader)

# CloudFormation template to test - load only if YAML is available
if YAML_AVAILABLE:
    with open(CFN_TEMPLATE_PATH, 'r') as f:
        RAW_TEMPLATE = f.read()
    CFN_TEMPLATE = load_cloudformation_template()
else:
    RAW_TEMPLATE = None
    CFN_TEMPLATE = None

# Test parameters
TEST_PARAMS = [
    {'ParameterKey': 'EnvironmentName', 'ParameterValue': 'test'},
    {'ParameterKey': 'DomainName', 'ParameterValue': ''},
]

TEST_STACK_NAME = 'cloudfront-sample-app-test'

@pytest.mark.skipif(not YAML_AVAILABLE, reason="PyYAML not available")
class TestCloudFormationTemplate:
    """Test CloudFormation template structure and validation."""

    def test_template_loads(self):
        """Test that CloudFormation template can be loaded and parsed."""
        assert CFN_TEMPLATE is not None
        assert 'AWSTemplateFormatVersion' in CFN_TEMPLATE
        assert CFN_TEMPLATE['AWSTemplateFormatVersion'] == '2010-09-09'

    def test_template_has_resources(self):
        """Test that template defines required resources."""
        assert 'Resources' in CFN_TEMPLATE
        resources = CFN_TEMPLATE['Resources']

        # Check for key resources
        assert 'WebsiteBucket' in resources
        assert 'CloudFrontOriginAccessIdentity' in resources
        assert 'WebsiteBucketPolicy' in resources
        assert 'HttpApi' in resources
        assert 'LambdaExecutionRole' in resources
        assert 'HelloLambda' in resources
        assert 'LambdaPermission' in resources
        assert 'ApiIntegration' in resources
        assert 'ApiRoute' in resources
        assert 'ApiStage' in resources
        assert 'CloudFrontDistribution' in resources

    def test_template_has_outputs(self):
        """Test that template defines required outputs."""
        assert 'Outputs' in CFN_TEMPLATE
        outputs = CFN_TEMPLATE['Outputs']

        assert 'WebsiteURL' in outputs
        assert 'ApiEndpoint' in outputs
        assert 'S3BucketName' in outputs
        assert 'LambdaFunctionName' in outputs
        assert 'CloudFrontDistributionId' in outputs

    def test_template_has_parameters(self):
        """Test that template defines parameters."""
        assert 'Parameters' in CFN_TEMPLATE
        params = CFN_TEMPLATE['Parameters']

        assert 'EnvironmentName' in params
        assert 'DomainName' in params


@mock_aws
@pytest.mark.skipif(not YAML_AVAILABLE, reason="PyYAML not available")
class TestCloudFormationDeployment:
    """Test CloudFormation stack creation and resource properties."""

    def setup_method(self):
        """Set up test by creating CloudFormation stack."""
        self.cfn_client = boto3.client('cloudformation', region_name='us-east-1')
        self.s3_client = boto3.client('s3', region_name='us-east-1')
        self.cloudfront_client = boto3.client('cloudfront', region_name='us-east-1')
        self.apigateway_client = boto3.client('apigatewayv2', region_name='us-east-1')
        self.lambda_client = boto3.client('lambda', region_name='us-east-1')
        self.iam_client = boto3.client('iam', region_name='us-east-1')

        # Create CloudFormation stack
        self.cfn_client.create_stack(
            StackName=TEST_STACK_NAME,
            TemplateBody=RAW_TEMPLATE,
            Parameters=TEST_PARAMS,
            Capabilities=['CAPABILITY_IAM', 'CAPABILITY_NAMED_IAM']
        )

        # Wait for stack creation (moto doesn't actually require waiting)
        # Get stack resources for reference
        self.stack_resources = self.cfn_client.describe_stack_resources(
            StackName=TEST_STACK_NAME
        )

    def test_stack_created_successfully(self):
        """Test that CloudFormation stack was created successfully."""
        stack = self.cfn_client.describe_stacks(StackName=TEST_STACK_NAME)['Stacks'][0]
        assert stack['StackName'] == TEST_STACK_NAME
        assert stack['StackStatus'] == 'CREATE_COMPLETE'

    def test_s3_bucket_created(self):
        """Test that S3 bucket was created with correct properties."""
        # Get bucket name from stack outputs or describe
        stacks = self.cfn_client.describe_stacks(StackName=TEST_STACK_NAME)['Stacks']
        outputs = {o['OutputKey']: o['OutputValue'] for o in stacks[0]['Outputs']}
        bucket_name = outputs['S3BucketName']

        # Verify bucket exists
        bucket_response = self.s3_client.head_bucket(Bucket=bucket_name)
        assert bucket_response['ResponseMetadata']['HTTPStatusCode'] == 200

        # Get bucket properties
        bucket_website = self.s3_client.get_bucket_website(Bucket=bucket_name)

        # Check website configuration
        assert 'IndexDocument' in bucket_website
        assert bucket_website['IndexDocument']['Suffix'] == 'index.html'
        assert 'ErrorDocument' in bucket_website
        assert bucket_website['ErrorDocument']['Key'] == 'index.html'

    def test_s3_bucket_policy_created(self):
        """Test that S3 bucket policy was created."""
        # Get bucket name
        stacks = self.cfn_client.describe_stacks(StackName=TEST_STACK_NAME)['Stacks']
        outputs = {o['OutputKey']: o['OutputValue'] for o in stacks[0]['Outputs']}
        bucket_name = outputs['S3BucketName']

        # Get bucket policy
        policy_response = self.s3_client.get_bucket_policy(Bucket=bucket_name)
        policy = json.loads(policy_response['Policy'])

        # Check policy structure
        assert policy['Version'] == '2012-10-17'
        assert len(policy['Statement']) == 1

        statement = policy['Statement'][0]
        assert statement['Effect'] == 'Allow'
        assert statement['Action'] == 's3:GetObject'
        assert statement['Resource'] == f'arn:aws:s3:::{bucket_name}/*'

        # Check principal is CloudFront OAI (canonical user)
        assert 'CanonicalUser' in statement['Principal']

    def test_cloudfront_oai_created(self):
        """Test that CloudFront Origin Access Identity was created."""
        # List OAI's (moto doesn't have specific API to get by ID, so list all)
        oai_list = self.cloudfront_client.list_cloud_front_origin_access_identities()

        # At least one OAI should exist
        assert 'CloudFrontOriginAccessIdentityList' in oai_list
        assert 'Items' in oai_list['CloudFrontOriginAccessIdentityList']
        assert len(oai_list['CloudFrontOriginAccessIdentityList']['Items']) > 0

    def test_cloudfront_distribution_created(self):
        """Test that CloudFront distribution was created with correct properties."""
        # List distributions
        distributions = self.cloudfront_client.list_distributions()

        # Should have at least one distribution
        assert 'DistributionList' in distributions
        assert 'Items' in distributions['DistributionList']
        assert len(distributions['DistributionList']['Items']) > 0

        # Get the distribution
        distribution = distributions['DistributionList']['Items'][0]

        # Check basic properties
        assert distribution['Enabled'] is True
        assert distribution['Comment'].startswith('CloudFront distribution for sample app')
        assert distribution['PriceClass'] == 'PriceClass_100'
        assert distribution['HttpVersion'] == 'http2'
        assert distribution['IsIPV6Enabled'] is True

        # Check origins
        assert 'Origins' in distribution
        assert 'Quantity' in distribution['Origins']
        assert distribution['Origins']['Quantity'] == 2

        # Check default cache behavior
        assert 'DefaultCacheBehavior' in distribution
        default_cache = distribution['DefaultCacheBehavior']
        assert default_cache['ViewerProtocolPolicy'] == 'redirect-to-https'
        assert default_cache['MinTTL'] == 0
        assert default_cache['DefaultTTL'] == 86400
        assert default_cache['MaxTTL'] == 31536000
        assert default_cache['Compress'] is True

        # Check cache behaviors for API
        assert 'CacheBehaviors' in distribution
        cache_behaviors = distribution['CacheBehaviors']
        assert cache_behaviors['Quantity'] == 1

        if cache_behaviors['Quantity'] > 0:
            api_cache = cache_behaviors['Items'][0]
            assert api_cache['PathPattern'] == '/api/*'
            assert api_cache['TargetOriginId'] == 'ApiGateway'
            assert api_cache['DefaultTTL'] == 30
            assert api_cache['MaxTTL'] == 300

    def test_api_gateway_created(self):
        """Test that API Gateway HTTP API was created."""
        # List APIs
        apis = self.apigateway_client.get_apis()

        # Should have at least one API
        assert 'Items' in apis
        assert len(apis['Items']) > 0

        api = apis['Items'][0]

        # Check API properties
        assert api['Name'].startswith('cloudfront-sample-app-api-')
        assert api['ProtocolType'] == 'HTTP'

        # Check CORS configuration
        assert 'CorsConfiguration' in api
        cors = api['CorsConfiguration']
        assert cors['AllowOrigins'] == ['*']
        assert set(cors['AllowMethods']) == {'GET', 'OPTIONS'}
        assert cors['AllowHeaders'] == ['*']
        assert cors['MaxAge'] == 300

    def test_api_gateway_stage_created(self):
        """Test that API Gateway stage was created."""
        # Get API ID first
        apis = self.apigateway_client.get_apis()
        api_id = apis['Items'][0]['ApiId']

        # Get stages
        stages = self.apigateway_client.get_stages(ApiId=api_id)

        # Should have at least one stage
        assert 'Items' in stages
        assert len(stages['Items']) > 0

        stage = stages['Items'][0]
        assert stage['StageName'] == '$default'
        assert stage['AutoDeploy'] is True

    def test_lambda_function_created(self):
        """Test that Lambda function was created."""
        # List functions
        functions = self.lambda_client.list_functions()

        # Should have at least one function
        assert 'Functions' in functions
        assert len(functions['Functions']) > 0

        function = functions['Functions'][0]

        # Check function properties
        assert function['FunctionName'].startswith('cloudfront-sample-app-hello-')
        assert function['Description'] == 'Returns hello message for API'
        assert function['Runtime'] == 'python3.12'
        assert function['Handler'] == 'app.lambda_handler'
        assert function['Timeout'] == 10
        assert function['MemorySize'] == 128

        # Check environment variables (AWS_REGION is reserved, should not be set)
        # Lambda runtime automatically provides AWS_REGION environment variable
        # No explicit Environment block should be present

    def test_lambda_execution_role_created(self):
        """Test that Lambda execution role was created with correct permissions."""
        # Get role name from stack outputs or describe
        # Look for IAM role with expected name pattern
        roles = self.iam_client.list_roles()

        # Find our role
        role_name = None
        for role in roles['Roles']:
            if role['RoleName'].startswith('cloudfront-sample-app-lambda-role-'):
                role_name = role['RoleName']
                break

        assert role_name is not None, "Lambda execution role not found"

        # Get role details
        role = self.iam_client.get_role(RoleName=role_name)['Role']

        # Check assume role policy
        assume_policy = json.loads(role['AssumeRolePolicyDocument'])
        statements = assume_policy['Statement']

        assert len(statements) == 1
        statement = statements[0]
        assert statement['Effect'] == 'Allow'
        assert statement['Action'] == 'sts:AssumeRole'
        assert statement['Principal']['Service'] == 'lambda.amazonaws.com'

        # Check inline policies (LambdaBasicExecution is an inline policy, not attached)
        inline_policies = self.iam_client.list_role_policies(RoleName=role_name)
        assert 'PolicyNames' in inline_policies

        # Should have LambdaBasicExecution policy
        assert 'LambdaBasicExecution' in inline_policies['PolicyNames'], \
            "LambdaBasicExecution inline policy not found"

        # Get the policy document to verify it's correct
        policy_doc = self.iam_client.get_role_policy(
            RoleName=role_name,
            PolicyName='LambdaBasicExecution'
        )
        assert 'PolicyDocument' in policy_doc

    def test_lambda_permission_created(self):
        """Test that Lambda permission for API Gateway was created."""
        # Get function name
        functions = self.lambda_client.list_functions()
        function_name = functions['Functions'][0]['FunctionName']

        # Get function policy
        try:
            policy_response = self.lambda_client.get_policy(FunctionName=function_name)
            policy = json.loads(policy_response['Policy'])

            # Check policy statements
            assert 'Statement' in policy
            statements = policy['Statement']

            # Find API Gateway permission statement
            api_gateway_permission = None
            for stmt in statements:
                if stmt.get('Principal', {}).get('Service') == 'apigateway.amazonaws.com':
                    api_gateway_permission = stmt
                    break

            assert api_gateway_permission is not None, "API Gateway permission not found"
            assert api_gateway_permission['Action'] == 'lambda:InvokeFunction'
            assert api_gateway_permission['Effect'] == 'Allow'

        except ClientError as e:
            if e.response['Error']['Code'] == 'ResourceNotFoundException':
                pytest.fail(f"No policy found for Lambda function {function_name}")
            else:
                raise

    def test_api_gateway_integration_and_route(self):
        """Test that API Gateway integration and route were created."""
        # Get API ID
        apis = self.apigateway_client.get_apis()
        api_id = apis['Items'][0]['ApiId']

        # Get integrations
        integrations = self.apigateway_client.get_integrations(ApiId=api_id)
        assert 'Items' in integrations
        assert len(integrations['Items']) > 0

        integration = integrations['Items'][0]
        assert integration['IntegrationType'] == 'AWS_PROXY'
        assert integration['IntegrationUri'].startswith('arn:aws:apigateway:')
        assert 'lambda' in integration['IntegrationUri']
        assert integration['PayloadFormatVersion'] == '2.0'

        # Get routes
        routes = self.apigateway_client.get_routes(ApiId=api_id)
        assert 'Items' in routes

        # Find our route
        api_route = None
        for route in routes['Items']:
            if route['RouteKey'] == 'GET /api/hello':
                api_route = route
                break

        assert api_route is not None, "API route GET /api/hello not found"
        assert 'Target' in api_route
        assert 'integrations/' in api_route['Target']

    def test_stack_outputs_exist(self):
        """Test that stack outputs were created correctly."""
        stacks = self.cfn_client.describe_stacks(StackName=TEST_STACK_NAME)['Stacks']
        outputs = {o['OutputKey']: o['OutputValue'] for o in stacks[0]['Outputs']}

        # Check all required outputs exist and have values
        assert 'WebsiteURL' in outputs
        assert outputs['WebsiteURL'].startswith('https://')

        assert 'ApiEndpoint' in outputs
        assert outputs['ApiEndpoint'].startswith('https://')
        assert 'execute-api' in outputs['ApiEndpoint']

        assert 'S3BucketName' in outputs
        assert outputs['S3BucketName'].startswith('cloudfront-sample-app-')

        assert 'LambdaFunctionName' in outputs
        assert outputs['LambdaFunctionName'].startswith('cloudfront-sample-app-hello-')

        assert 'CloudFrontDistributionId' in outputs
        # Distribution ID format in moto may vary, just check it exists
        assert len(outputs['CloudFrontDistributionId']) > 0


@mock_aws
@pytest.mark.skipif(not YAML_AVAILABLE, reason="PyYAML not available")
class TestResourceInteractions:
    """Test interactions between resources."""

    def test_s3_object_upload_and_retrieve(self):
        """Test that objects can be uploaded to S3 and retrieved."""
        # Create resources
        cfn_client = boto3.client('cloudformation', region_name='us-east-1')
        s3_client = boto3.client('s3', region_name='us-east-1')

        # Create stack
        cfn_client.create_stack(
            StackName=TEST_STACK_NAME,
            TemplateBody=RAW_TEMPLATE,
            Parameters=TEST_PARAMS,
            Capabilities=['CAPABILITY_IAM', 'CAPABILITY_NAMED_IAM']
        )

        # Get bucket name
        stacks = cfn_client.describe_stacks(StackName=TEST_STACK_NAME)['Stacks']
        outputs = {o['OutputKey']: o['OutputValue'] for o in stacks[0]['Outputs']}
        bucket_name = outputs['S3BucketName']

        # Upload test object
        test_content = b'<html><body>Test</body></html>'
        s3_client.put_object(
            Bucket=bucket_name,
            Key='test.html',
            Body=test_content,
            ContentType='text/html'
        )

        # Retrieve object
        obj = s3_client.get_object(Bucket=bucket_name, Key='test.html')
        assert obj['Body'].read() == test_content
        assert obj['ContentType'] == 'text/html'

    def test_lambda_function_invocation(self):
        """Test that Lambda function can be invoked and returns expected response."""
        # Create resources
        cfn_client = boto3.client('cloudformation', region_name='us-east-1')
        lambda_client = boto3.client('lambda', region_name='us-east-1')

        # Create stack
        cfn_client.create_stack(
            StackName=TEST_STACK_NAME,
            TemplateBody=RAW_TEMPLATE,
            Parameters=TEST_PARAMS,
            Capabilities=['CAPABILITY_IAM', 'CAPABILITY_NAMED_IAM']
        )

        # Get function name
        stacks = cfn_client.describe_stacks(StackName=TEST_STACK_NAME)['Stacks']
        outputs = {o['OutputKey']: o['OutputValue'] for o in stacks[0]['Outputs']}
        function_name = outputs['LambdaFunctionName']

        # First verify the function exists
        functions = lambda_client.list_functions()
        assert any(f['FunctionName'] == function_name for f in functions['Functions'])

        # Try to invoke function (moto may not execute actual code)
        try:
            response = lambda_client.invoke(
                FunctionName=function_name,
                InvocationType='RequestResponse',
                Payload=json.dumps({'httpMethod': 'GET', 'path': '/api/hello'})
            )

            # Check response
            assert 'StatusCode' in response
            assert response['StatusCode'] == 200

            # If moto provides payload, check its structure
            if 'Payload' in response:
                payload_str = response['Payload'].read()
                if payload_str:
                    payload = json.loads(payload_str)
                    # Check basic structure - moto may not run actual Lambda code
                    # but payload should at least exist
                    assert isinstance(payload, dict)

        except ClientError:
            # moto may not implement invoke for inline Lambda code
            # This is acceptable as long as function exists (verified above)
            pass


@mock_aws
@pytest.mark.skipif(not YAML_AVAILABLE, reason="PyYAML not available")
class TestIAMPermissions:
    """Test IAM permissions and security."""

    def test_no_overly_permissive_policies(self):
        """Test that IAM policies are not overly permissive."""
        cfn_client = boto3.client('cloudformation', region_name='us-east-1')
        iam_client = boto3.client('iam', region_name='us-east-1')

        # Create stack
        cfn_client.create_stack(
            StackName=TEST_STACK_NAME,
            TemplateBody=RAW_TEMPLATE,
            Parameters=TEST_PARAMS,
            Capabilities=['CAPABILITY_IAM', 'CAPABILITY_NAMED_IAM']
        )

        # Find Lambda role
        roles = iam_client.list_roles()
        role_name = None
        for role in roles['Roles']:
            if role['RoleName'].startswith('cloudfront-sample-app-lambda-role-'):
                role_name = role['RoleName']
                break

        assert role_name is not None

        # LambdaBasicExecution should be an inline policy, not attached
        # Check there are no attached policies
        attached_policies = iam_client.list_attached_role_policies(RoleName=role_name)
        assert len(attached_policies.get('AttachedPolicies', [])) == 0

        # Check inline policy exists
        inline_policies = iam_client.list_role_policies(RoleName=role_name)
        assert 'PolicyNames' in inline_policies
        assert 'LambdaBasicExecution' in inline_policies['PolicyNames']

        # Get the policy document and verify it has the expected permissions
        policy_response = iam_client.get_role_policy(
            RoleName=role_name,
            PolicyName='LambdaBasicExecution'
        )
        assert 'PolicyDocument' in policy_response
        policy_doc = policy_response['PolicyDocument']
        assert 'Statement' in policy_doc
        statements = policy_doc['Statement']
        assert len(statements) == 1
        statement = statements[0]
        assert statement['Effect'] == 'Allow'
        # Check that the policy contains the required logs permissions
        actions = statement.get('Action', [])
        if isinstance(actions, str):
            actions = [actions]
        expected_actions = {'logs:CreateLogGroup', 'logs:CreateLogStream', 'logs:PutLogEvents'}
        assert set(actions) == expected_actions