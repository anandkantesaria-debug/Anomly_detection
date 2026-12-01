# Zero-Cost AWS & Local Demo Guide ($0.00 Architecture)

Your goal is to showcase a **production-style MLOps stack on your resume and in live interviews** while paying **$0.00/month**. Because you are running demos rather than 24/7 factory traffic, you can achieve the entire 9-item architecture for free by combining **local-first MLOps tools**, **GitHub Actions free runners**, and **AWS Always Free serverless services**.

---

## 1. Cost Breakdown Across All 9 Items

| Item | Component | Where It Runs for Demo | Monthly Cost | Why It Costs $0 |
| :---: | :--- | :--- | :---: | :--- |
| **1** | Docker & Compose | Your laptop | **$0.00** | Local Docker Desktop / Engine |
| **2** | FastAPI Service | Laptop + AWS Lambda | **$0.00** | Free locally; Always Free on Lambda |
| **3** | `pytest` + GitHub Actions CI | GitHub Runners | **$0.00** | Unlimited on public repos (2,000 min/mo private) |
| **4** | DVC Data Versioning | Local folder / DagsHub (or S3 <5 GB) | **$0.00** | Local remote is free; DagsHub free tier = 10 GB |
| **5** | MLflow Tracking & Registry | Local `sqlite:///mlflow.db` | **$0.00** | No EC2 / RDS server needed |
| **6** | Serverless API | AWS Lambda + Function URL | **$0.00** | **Always Free**: 1M requests + 400K GB-s / month |
| **7** | CD Pipeline | GitHub Actions + AWS OIDC | **$0.00** | IAM OIDC & STS are completely free |
| **8** | Terraform IaC | Local CLI + local/free state | **$0.00** | Terraform CLI is free; resources fit Always Free |
| **9** | Monitoring & Drift | DynamoDB + CloudWatch + `drift.py` | **$0.00** | DynamoDB 25 GB & CloudWatch 5 GB Always Free |
| **UI** | Streamlit Dashboard | Render (existing) / Streamlit Cloud / Laptop | **$0.00** | Free tier UI calling AWS Lambda Function URL |

---

## 2. Two Modes: Local-Only vs. Live AWS Demo

### Mode A: 100% Offline / Local Stack (Items 1–5 + Local Item 9)
You can build and record a complete demo of Items 1, 2, 3, 4, 5, and local monitoring/drift **without ever opening an AWS account**:
- `docker compose up` starts FastAPI (`:8000`), Streamlit (`:8501`), and MLflow UI (`:5000`).
- DVC tracks `data/` and `models/` in a local remote directory.
- Monitoring writes to `data/monitoring/predictions_log.jsonl` and generates drift reports locally.

### Mode B: Live AWS Serverless Stack (Items 6–9)
When you want real AWS links, CloudWatch logs, DynamoDB tables, and GitHub-to-ECR OIDC deployments to show recruiters:
- **Compute:** AWS Lambda Container Image (`1024 MB` RAM). Idle cost = **$0.00/hour**. Even 1,000 demo API calls/month uses `<0.3%` of the **Always Free** allowance (1,000,000 requests & 400,000 GB-s/month).
- **Endpoint:** **Lambda Function URL** instead of API Gateway or an Application Load Balancer (**$0.00** — no hourly ALB fees, no API Gateway per-million fee needed for a demo).
- **Database:** **DynamoDB On-Demand** (`PAY_PER_REQUEST`) fits inside the **25 GB Always Free** storage + 200M free requests/month tier.
- **Logs:** **CloudWatch Log Group** with `retention_in_days = 7` stays well below the **5 GB Always Free** ingestion/archive cap.

---

## 3. The 5 AWS "Hidden Bill Traps" to Strictly Avoid

Even on an AWS Free Plan or Always Free account, these mistakes cause surprise charges:

1. **ECR Image Storage Over 500 MB (Trap #1)**
   - *Rule:* AWS ECR Free Tier gives **500 MB/month** of private repository storage (or use Public ECR / 1 small image).
   - *Our Safeguard:*
     - `Dockerfile.lambda` excludes `streamlit`, `plotly`, `pyarrow`, and `data/raw/`, keeping the compressed image small.
     - Terraform configures an **`aws_ecr_lifecycle_policy` keeping only `countNumber = 1` latest image**, automatically deleting older pushes immediately.
     - After your interview/demo, `terraform destroy` deletes the ECR repository completely.
2. **NAT Gateways (~$32/month)**
   - *Rule:* Never put your Lambda inside a custom VPC with a NAT Gateway. Our Lambda runs in the default AWS-managed network with **no VPC and no NAT Gateway ($0.00)**.
3. **Application Load Balancers (~$16–22/month)**
   - *Rule:* Do not attach an ALB. Use a **Lambda Function URL** (`$0.00`).
4. **24/7 EC2, ECS Fargate, or RDS Databases**
   - *Rule:* Keep MLflow on local SQLite (`mlflow.db`) and keep Streamlit on **Render / Streamlit Community Cloud / localhost** rather than running an EC2 instance or RDS database 24/7.
5. **Infinite CloudWatch Log Retention / S3 Versioning Bloat**
   - *Rule:* Always set `retention_in_days = 7` on CloudWatch Log Groups, and never push the 2.5 GB `data/raw` dataset to S3 unless you delete it after demoing (S3 free tier is 5 GB total across the account for 12 months / Free Plan credits).

---

## 4. Mandatory First Step Before Touching AWS: Set a $1.00 Budget Alarm

Before deploying Item 6 or Item 8, configure a **$1.00 alert** in the AWS Console (and Item 8 also creates one via Terraform):

1. Sign into **AWS Console** → search **Billing and Cost Management** → **Budgets**.
2. Click **Create budget** → **Use a template (simplified)** → **Zero spend budget** (alerts as soon as spend exceeds `$0.01`).
3. Enter your personal email address.
4. Also enable **Free Tier usage alerts** under **Billing Preferences** so AWS emails you if any service hits 85% of its Free Tier limit.

---

## 5. The "Demo Day Workflow" (Zero Ongoing Risk)

To keep your portfolio live **without worrying about background charges**:

### Option 1: Keep Always-Free Lambda Running ($0.00 if ECR < 500 MB)
- Verify ECR repository size in AWS Console → **ECR → Repositories → Images** is under 500 MB (and lifecycle policy keeps max 1 image).
- Keep Streamlit on Render or Streamlit Cloud pointing to the Lambda Function URL.
- Check **AWS Cost Explorer** once a week for the first month to confirm `$0.00`.

### Option 2: Spin-Up / Tear-Down for Interviews (Guaranteed $0.00)
1. **Before recording a demo video or before an interview:**
   ```powershell
   cd infra
   terraform apply -auto-approve
   ```
   (Takes ~2 minutes; outputs the live Lambda Function URL.)
2. **Record a 2-minute Loom/screen recording + screenshots** showing:
   - GitHub Actions CI/CD green workflow
   - MLflow experiment runs
   - Live Streamlit dashboard hitting the AWS Lambda endpoint
   - DynamoDB items + CloudWatch logs + Evidently/KS drift report
3. **After your demo / interview week:**
   ```powershell
   cd infra
   terraform destroy -auto-approve
   ```
   Every AWS resource (Lambda, ECR repo + images, DynamoDB table, CloudWatch logs, IAM roles) is cleanly removed. When an interviewer asks to see it live, `terraform apply` restores the entire cloud environment in ~2 minutes.
