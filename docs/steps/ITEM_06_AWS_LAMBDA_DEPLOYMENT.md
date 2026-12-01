# Item 6 — Serverless Container Deployment on AWS Lambda + ECR

## 1. What This Item Does & Why It Matters for Your MLOps Resume
Instead of paying monthly for an always-on EC2 instance or ECS Fargate container while nobody is viewing your portfolio, **Item 6 deploys your FastAPI inference service inside an AWS Lambda Container Image** wrapped with `Mangum` and exposed via a **Lambda Function URL**. When nobody calls it, compute scales to **zero** (`$0.00`). When your Streamlit app (or an interviewer) sends a vibration snapshot, Lambda spins up and scores it in milliseconds.

**Resume Signal:** Shows cloud-native serverless ML deployment on AWS, container image size optimization (stripping UI dependencies for Lambda cold-start & ECR limits), and ASGI-to-Lambda adaptation (`Mangum`).

---

## 2. How It Fits Into This Project
We keep **two clean boundaries**:
1. `Dockerfile` (Item 1) → full local/dev/dashboard container.
2. `Dockerfile.lambda` (Item 6) → ultra-slim AWS Lambda inference container built from `public.ecr.aws/lambda/python:3.12` containing **only** `pronostia` inference code + `models/bearing_phm_pipeline.joblib` (no `streamlit`, `plotly`, `pyarrow`, or `data/raw`).

```mermaid
flowchart LR
  UI["Streamlit Dashboard\n(Render / Streamlit Cloud / Local)"] -->|"HTTPS POST /predict/snapshot"| FURL["AWS Lambda Function URL\n($0.00, no API Gateway/ALB)"]
  FURL --> LAM["Lambda Container\n(Dockerfile.lambda + Mangum)"]
  LAM --> API["FastAPI app (src/pronostia/api.py)"]
  API --> MOD["models/bearing_phm_pipeline.joblib"]
```

---

## 3. Files Created / Modified in This Step
- **[NEW] `src/pronostia/lambda_handler.py`**:
  - Imports `app` from `pronostia.api` and exports `handler = Mangum(app, lifespan="off")`.
- **[NEW] `Dockerfile.lambda`**:
  - Base image: `public.ecr.aws/lambda/python:3.12`.
  - Installs minimal runtime dependencies (`numpy`, `pandas`, `scipy`, `scikit-learn`, `joblib`, `fastapi`, `mangum`, `pydantic`) into `${LAMBDA_TASK_ROOT}`.
  - Copies `src/pronostia/` and `models/bearing_phm_pipeline.joblib`.
  - Sets `CMD ["pronostia.lambda_handler.handler"]`.
- **[MODIFY] `pyproject.toml`**:
  - Adds `mangum` under `[project.optional-dependencies] aws`.

---

## 4. Zero-Cost Strategy for This Step
- **AWS Lambda:** **Always Free** — `1,000,000` requests/month and `400,000 GB-seconds` of compute/month. With `1024 MB` RAM and ~300 ms per call, you get **over 1.3 million free inference calls every month forever**.
- **Lambda Function URL:** **`$0.00`** (avoids ~$16–22/month ALB costs).
- **Amazon ECR:** Free tier includes **500 MB/month** of private image storage. Our stripped-down `Dockerfile.lambda` + 1-image lifecycle policy (Item 8) keeps storage well below 500 MB.
- **No NAT Gateway / No VPC:** Lambda runs in default AWS networking (`$0.00`).

---

## 5. Step-by-Step Commands to Build, Run & Verify
*(To be run after we implement Item 6)*

```powershell
# 1. Build the Lambda container image locally
docker build -f Dockerfile.lambda -t pronostia-lambda:local .

# 2. Test locally using AWS Lambda Runtime Interface Emulator (built into base image!)
docker run --rm -p 9000:8080 pronostia-lambda:local

# 3. In a second terminal, send a simulated Lambda Function URL HTTP event for GET /health
curl -XPOST "http://localhost:9000/2015-03-31/functions/function/invocations" `
  -H "Content-Type: application/json" `
  -d '{"version":"2.0","routeKey":"GET /health","rawPath":"/health","requestContext":{"http":{"method":"GET","path":"/health"}}}'
```

*(Note: Pushing to AWS ECR and creating the Lambda resource happens cleanly via Terraform in Item 8 and CD in Item 7.)*

---

## 6. Interview Talking Points
> *"For zero-idle-cost model serving, I packaged the FastAPI inference service into a slim AWS Lambda container image using Mangum and a Function URL. I stripped out Streamlit, Plotly, and raw training data from `Dockerfile.lambda` to reduce cold-start latency and stay comfortably inside ECR's 500 MB free storage limit and Lambda's 400K GB-seconds Always Free tier."*
