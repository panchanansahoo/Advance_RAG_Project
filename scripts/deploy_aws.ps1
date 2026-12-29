<#
.SYNOPSIS
  Deploys the FastAPI backend to AWS Lambda behind API Gateway (HTTP API v2)
  with an Amazon S3 documents bucket using only AWS CLI + Docker (no SAM CLI required).

.EXAMPLE
  .\scripts\deploy_aws.ps1 -Region us-east-1 -StackName rag-assistant `
    -AuthSecret "<long-random-secret>" -DatabaseUrl "<postgres-uri>" `
    -LlmProvider gemini -EmbeddingProvider gemini -GoogleApiKey "<key>" `
    -VectorDbProvider pinecone -PineconeApiKey "<key>"
#>

param(
    [Parameter(Mandatory = $false)][string]$Region = "us-east-1",
    [Parameter(Mandatory = $false)][string]$StackName = "advanced-multimodal-rag",
    [Parameter(Mandatory = $false)][string]$RepositoryName = "advanced-multimodal-rag-lambda",
    [Parameter(Mandatory = $true)][string]$AuthSecret,
    [Parameter(Mandatory = $true)][string]$DatabaseUrl,
    [Parameter(Mandatory = $false)][string]$LlmProvider = "gemini",
    [Parameter(Mandatory = $false)][string]$EmbeddingProvider = "gemini",
    [Parameter(Mandatory = $false)][string]$VectorDbProvider = "pinecone",
    [Parameter(Mandatory = $false)][string]$GoogleApiKey = "",
    [Parameter(Mandatory = $false)][string]$OpenAiApiKey = "",
    [Parameter(Mandatory = $false)][string]$GroqApiKey = "",
    [Parameter(Mandatory = $false)][string]$PineconeApiKey = ""
)

$ErrorActionPreference = "Stop"

Write-Host "1/6 Verifying AWS identity..."
$AccountId = aws sts get-caller-identity --query Account --output text
if (-not $AccountId) { throw "AWS credentials not configured. Run 'aws login' or 'aws configure'." }
Write-Host "Using AWS Account: $AccountId in $Region"

$EcrUri = "$AccountId.dkr.ecr.$Region.amazonaws.com/$RepositoryName"
$ImageTag = "latest"
$ImageUri = "${EcrUri}:${ImageTag}"
$BucketName = "$StackName-docs-$AccountId-$Region".ToLower()
$RoleName = "$StackName-lambda-role"
$FunctionName = "$StackName-api"

Write-Host "2/6 Ensuring ECR repository '$RepositoryName' exists..."
aws ecr describe-repositories --repository-names $RepositoryName --region $Region 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    aws ecr create-repository --repository-name $RepositoryName --region $Region | Out-Null
}

Write-Host "3/6 Building and pushing Lambda container image ($ImageUri)..."
aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin "$AccountId.dkr.ecr.$Region.amazonaws.com"
docker build -f Dockerfile.lambda -t "${RepositoryName}:${ImageTag}" .
docker tag "${RepositoryName}:${ImageTag}" $ImageUri
docker push $ImageUri

Write-Host "4/6 Ensuring S3 bucket '$BucketName' exists..."
aws s3api head-bucket --bucket $BucketName 2>$null
if ($LASTEXITCODE -ne 0) {
    if ($Region -eq "us-east-1") {
        aws s3api create-bucket --bucket $BucketName --region $Region | Out-Null
    } else {
        aws s3api create-bucket --bucket $BucketName --region $Region --create-bucket-configuration LocationConstraint=$Region | Out-Null
    }
    aws s3api put-public-access-block --bucket $BucketName --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true | Out-Null
    aws s3api put-bucket-encryption --bucket $BucketName --server-side-encryption-configuration '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}' | Out-Null
}

Write-Host "5/6 Ensuring IAM execution role '$RoleName' exists..."
$RoleArn = aws iam get-role --role-name $RoleName --query Role.Arn --output text 2>$null
if (-not $RoleArn) {
    $TrustPolicy = '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
    $RoleArn = aws iam create-role --role-name $RoleName --assume-role-policy-document $TrustPolicy --query Role.Arn --output text
    aws iam attach-role-policy --role-name $RoleName --policy-arn "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole" | Out-Null
    $S3Policy = "{""Version"":""2012-10-17"",""Statement"":[{""Effect"":""Allow"",""Action"":[""s3:GetObject"",""s3:PutObject"",""s3:DeleteObject"",""s3:ListBucket""],""Resource"":[""arn:aws:s3:::$BucketName"",""arn:aws:s3:::$BucketName/*""]}]}"
    aws iam put-role-policy --role-name $RoleName --policy-name "$StackName-s3-crud" --policy-document $S3Policy | Out-Null
    Write-Host "Waiting 10s for IAM role propagation..."
    Start-Sleep -Seconds 10
}

Write-Host "6/6 Creating/updating Lambda function '$FunctionName' and HTTP API Gateway..."
$EnvVars = @{
    APP_ENV            = "production"
    DEBUG              = "false"
    AUTH_SECRET        = $AuthSecret
    DATABASE_PROVIDER  = "postgres"
    DATABASE_URL       = $DatabaseUrl
    STORAGE_PROVIDER   = "s3"
    S3_BUCKET          = $BucketName
    S3_REGION          = $Region
    S3_PREFIX          = "documents/"
    LLM_PROVIDER       = $LlmProvider
    EMBEDDING_PROVIDER = $EmbeddingProvider
    VECTOR_DB_PROVIDER = $VectorDbProvider
    GOOGLE_API_KEY     = $GoogleApiKey
    OPENAI_API_KEY     = $OpenAiApiKey
    GROQ_API_KEY       = $GroqApiKey
    PINECONE_API_KEY   = $PineconeApiKey
} | ConvertTo-Json -Compress
$EnvArg = "{""Variables"":$EnvVars}"

aws lambda get-function --function-name $FunctionName --region $Region 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    aws lambda create-function `
        --function-name $FunctionName `
        --package-type Image `
        --code "ImageUri=$ImageUri" `
        --role $RoleArn `
        --timeout 60 `
        --memory-size 2048 `
        --environment $EnvArg `
        --region $Region | Out-Null
} else {
    aws lambda update-function-code --function-name $FunctionName --image-uri $ImageUri --region $Region | Out-Null
    aws lambda wait function-updated --function-name $FunctionName --region $Region
    aws lambda update-function-configuration --function-name $FunctionName --timeout 60 --memory-size 2048 --environment $EnvArg --region $Region | Out-Null
}

$ApiEndpoint = aws apigatewayv2 get-apis --region $Region --query "Items[?Name=='$StackName-http-api'].ApiEndpoint | [0]" --output text
if (-not $ApiEndpoint -or $ApiEndpoint -eq "None") {
    $FuncArn = aws lambda get-function --function-name $FunctionName --region $Region --query Configuration.FunctionArn --output text
    $ApiEndpoint = aws apigatewayv2 create-api `
        --name "$StackName-http-api" `
        --protocol-type HTTP `
        --target $FuncArn `
        --cors-configuration 'AllowOrigins=["*"],AllowMethods=["*"],AllowHeaders=["*"]' `
        --region $Region `
        --query ApiEndpoint --output text
    aws lambda add-permission `
        --function-name $FunctionName `
        --statement-id "apigateway-invoke" `
        --action "lambda:InvokeFunction" `
        --principal "apigateway.amazonaws.com" `
        --region $Region 2>$null | Out-Null
}

Write-Host ""
Write-Host "Deployment complete!"
Write-Host "  API Gateway URL : $ApiEndpoint"
Write-Host "  S3 Bucket       : $BucketName"
Write-Host "  Lambda Function : $FunctionName"
