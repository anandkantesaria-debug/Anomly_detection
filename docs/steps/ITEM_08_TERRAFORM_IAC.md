# Item 8 — Infrastructure as Code (IaC) with Terraform & Budget Guardrails

## 1. What This Item Does & Why It Matters for Your MLOps Resume
Clicking around the AWS Console creates fragile, undocumented infrastructure that's annoying to recreate and dangerous to leave running. **Item 8 codifies 100% of your AWS demo environment in Terraform (`infra/*.tf`)**, including ECR, IAM OIDC for GitHub Actions, AWS Lambda + Function URL, DynamoDB, CloudWatch Logs, and an automated **$1.00 AWS Budget alarm**.

With Terraform, you can stand up your entire cloud portfolio stack in ~2 minutes (`terraform apply`) and tear down every single billable surface in ~1 minute (`terraform destroy`) right after an interview.

**Resume Signal:** *"Infrastructure as Code (Terraform)"* is one of the highest-impact keywords for MLOps / ML Platform roles.

---

## 2. How It Fits Into This Project
```mermaid
flowchart TD
  TF["infra/*.tf (Terraform)"] --> ECR["ECR Repo\n+ Lifecycle Policy (keep 1 image)"]
  TF --> OIDC["IAM OIDC Provider + Deploy Role\n(for GitHub Actions CD)"]
  TF --> LAM["Lambda Function + Function URL\n(Always Free)"]
  TF --> DDB["DynamoDB Table\n(PAY_PER_REQUEST, Always Free)"]
  TF --> CW["CloudWatch Log Group\n(7-day retention, Always Free)"]
  TF --> BUD["AWS Budgets Alert\n($1.00 monthly email alarm)"]
```

---

## 3. Files Created / Modified in This Step
- **[NEW] `infra/variables.tf`**:
  - `aws_region` (default `us-east-1`), `project_name` (`pronostia-phm`), `github_repo` (e.g. `username/repo`), `alert_email`.
- **[NEW] `infra/main.tf`**:
  - `aws_ecr_repository` + `aws_ecr_lifecycle_policy` (`countNumber = 1`, expires untagged/old images immediately).
  - `aws_iam_openid_connect_provider` (`token.actions.githubusercontent.com`) + `aws_iam_role` restricted by `StringLike` condition to `repo:<github_repo>:ref:refs/heads/main`.
  - `aws_cloudwatch_log_group` with `retention_in_days = 7`.
  - `aws_dynamodb_table` (`pronostia_predictions`, `billing_mode = "PAY_PER_REQUEST"`, hash key `bearing`, range key `timestamp`).
  - `aws_lambda_function` (`package_type = "Image"`, `memory_size = 1024`, `timeout = 30`, env vars pointing to DynamoDB) + `aws_lambda_function_url`.
- **[NEW] `infra/budgets.tf`**:
  - `aws_budgets_budget` alerting `alert_email` if actual or forecasted monthly cost exceeds **$1.00**.
- **[NEW] `infra/outputs.tf`**:
  - Outputs `lambda_function_url`, `ecr_repository_url`, `github_deploy_role_arn`, and `dynamodb_table_name`.
- **[MODIFY] `.gitignore`**:
  - Ignores `infra/.terraform/`, `infra/*.tfstate*`, `infra/*.tfvars` so secrets/state stay local.

---

## 4. Zero-Cost Strategy for This Step
- **Terraform CLI & Local State:** **`$0.00`** (no Terraform Cloud paid tier, no paid S3 remote state bucket needed for a solo demo).
- **Hard Guardrails Baked Into Code:**
  - `aws_ecr_lifecycle_policy` caps stored images at **1** (<500 MB free limit).
  - `retention_in_days = 7` prevents CloudWatch Logs growth.
  - `PAY_PER_REQUEST` DynamoDB costs **$0.00** at rest and covers 25 GB Always Free.
  - `aws_budgets_budget` sends an immediate email warning at `$0.50` / `$1.00`.
  - `terraform destroy` cleans up 100% of resources after demoing.

---

## 5. Step-by-Step Commands to Build, Run & Verify
*(To be run after we implement Item 8)*

```powershell
# 1. Authenticate AWS CLI locally (one-time)
aws configure

# 2. Initialize & validate Terraform
cd infra
terraform init
terraform fmt -check
terraform validate

# 3. Preview and provision the zero-cost AWS stack
terraform plan -var="github_repo=YOUR_USER/YOUR_REPO" -var="alert_email=you@example.com"
terraform apply -var="github_repo=YOUR_USER/YOUR_REPO" -var="alert_email=you@example.com"

# 4. Tear down everything cleanly after your demo / interview
terraform destroy -var="github_repo=YOUR_USER/YOUR_REPO" -var="alert_email=you@example.com"
```

---

## 6. Interview Talking Points
> *"I provisioned the entire serverless ML stack declaratively with Terraform—including ECR with a 1-image lifecycle policy to stay within the 500 MB free tier, GitHub OIDC IAM trust, Lambda Function URL, DynamoDB On-Demand logging, 7-day CloudWatch log retention, and an AWS Budgets cost alarm—giving us reproducible spin-up and teardown in under two minutes."*
