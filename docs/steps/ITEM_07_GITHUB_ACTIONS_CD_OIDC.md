# Item 7 — Continuous Deployment (CD) with GitHub Actions + AWS OIDC

## 1. What This Item Does & Why It Matters for Your MLOps Resume
Manual `docker push` and AWS Console clicks don't scale. **Item 7 adds a Continuous Deployment (CD) workflow (`.github/workflows/cd.yml`)** that automatically builds `Dockerfile.lambda`, pushes it to Amazon ECR, updates the AWS Lambda function, and runs a live `/health` smoke test whenever `main` is updated.

Crucially, it authenticates to AWS using **OpenID Connect (OIDC)** instead of pasting static `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` strings into GitHub Secrets.

**Resume Signal:** Security-conscious cloud MLOps engineers use short-lived OIDC tokens scoped to a specific GitHub repository and branch. Mentioning *"keyless AWS OIDC CD from GitHub Actions to ECR & Lambda"* stands out immediately in interviews.

---

## 2. How It Fits Into This Project
```mermaid
flowchart LR
  PUSH["Push to main\n(after CI tests pass)"] --> OIDC["GitHub OIDC Token\n(15-min short-lived STS credentials)"]
  OIDC -->|"Assume IAM Deploy Role"| ECR["Push Image to Amazon ECR\n(Lifecycle deletes old images)"]
  ECR --> LAM["aws lambda update-function-code\n--image-uri ..."]
  LAM --> SMOKE["curl Lambda Function URL /health\nVerify 200 OK"]
```

---

## 3. Files Created / Modified in This Step
- **[NEW] `.github/workflows/cd.yml`**:
  - Permissions: `id-token: write`, `contents: read` (required for OIDC).
  - Trigger: `push` to `main` (scoped to `src/pronostia/**`, `Dockerfile.lambda`, `models/**`, or `workflow_dispatch`).
  - Steps:
    1. Checkout code.
    2. `aws-actions/configure-aws-credentials@v4` with `role-to-assume: ${{ secrets.AWS_DEPLOY_ROLE_ARN }}` and `aws-region: us-east-1`.
    3. `aws-actions/amazon-ecr-login@v2`.
    4. Build & push `Dockerfile.lambda` tagged with `${{ github.sha }}` and `latest`.
    5. Run `aws lambda update-function-code` and `aws lambda wait function-updated`.
    6. Smoke-test `GET ${LAMBDA_FUNCTION_URL}/health`.

---

## 4. Zero-Cost Strategy for This Step
- **GitHub Actions:** Free (unlimited on public repos; 2,000 free min/month on private repos).
- **AWS IAM OIDC & STS:** **`$0.00`**.
- **ECR Storage Safety:** Every push replaces the old image, and Terraform's `aws_ecr_lifecycle_policy` (Item 8) automatically expires older images so you never drift past the **500 MB free ECR limit**.

---

## 5. Step-by-Step Commands to Build, Run & Verify
*(Prerequisite: Apply Item 8 Terraform once so the ECR repo, Lambda function, and OIDC IAM Role exist)*

```powershell
# 1. Copy the Terraform output `github_deploy_role_arn` into GitHub:
#    Repo Settings -> Secrets and variables -> Actions -> New repository secret:
#    AWS_DEPLOY_ROLE_ARN = arn:aws:iam::<ACCOUNT_ID>:role/pronostia-github-deploy

# 2. Trigger CD manually or by pushing to main
git push origin main

# 3. Watch the CD workflow in GitHub -> Actions -> Deploy Lambda
#    Confirm ECR push + Lambda update + /health smoke check all pass.
```

---

## 6. Interview Talking Points
> *"I automated model and API deployments with GitHub Actions CD using keyless AWS OIDC federation instead of static IAM access keys. On merges to main, GitHub assumes a least-privilege IAM role scoped strictly to my repository, pushes the Lambda container image to ECR, updates the Lambda function, and smoke-tests the live Function URL."*
