"""Generate realistic sample technical PDFs and the 10-question golden evaluation dataset.

Usage:
    uv run python scripts/generate_sample_pdfs.py
"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT_DIR = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT_DIR / "data" / "pdfs"
EVAL_PATH = ROOT_DIR / "data" / "eval_questions.json"


DOCUMENTS: list[dict] = [
    {
        "doc_id": "data_security_policy",
        "filename": "data_security_policy.pdf",
        "title": "AndesCloud Engineering — Data Security & Privacy Policy (v3.2)",
        "pages": [
            [
                ("1. Data Classification and Encryption", "Heading2"),
                (
                    "All data stored across AndesCloud production systems is classified into four tiers: "
                    "Public, Internal, Confidential, and Restricted. Data classified as Confidential or Restricted "
                    "must be encrypted at rest using AES-256-GCM and in transit using TLS 1.3 at minimum. "
                    "TLS 1.1 and earlier versions are strictly prohibited across all environments."
                ),
                (
                    "Cryptographic key management is centralized in the corporate KMS. Customer Master Keys (CMKs) "
                    "must rotate automatically every 90 days, while external API keys and application secrets "
                    "must rotate every 60 days through automated secret vaults."
                ),
                ("2. Access Control and Least Privilege", "Heading2"),
                (
                    "Production database access is enforced via Role-Based Access Control (RBAC) and mandatory "
                    "multi-factor authentication (MFA) using FIDO2 hardware keys or TOTP. No engineer holds standing "
                    "write privileges in production; any intervention requires Just-In-Time (JIT) elevation approved by "
                    "a Tech Lead, capped at 4 hours with full audit logging."
                ),
            ],
            [
                ("3. Log Retention and Secure Deletion", "Heading2"),
                (
                    "Security audit logs are retained for 365 days in immutable (WORM) storage to satisfy SOC 2 Type II "
                    "compliance audits. Operational application logs are kept for 30 days in hot storage and 90 days "
                    "in cold archive before automated purge."
                ),
                (
                    "Upon receiving a right-to-erasure request (GDPR or equivalent regulation), the platform must "
                    "complete anonymization or physical deletion in primary databases within 15 business days, and "
                    "across backup snapshots within 30 calendar days."
                ),
                ("4. Security Incident Response", "Heading2"),
                (
                    "Severity P1 incidents (confirmed breach of Restricted data or compromised root credentials) "
                    "carry an initial response SLA of 15 minutes, 24/7. The Incident Response Team (CSIRT) must issue "
                    "a preliminary notification to the Security Committee within 2 hours and publish a blameless "
                    "post-mortem report within 72 hours of containment."
                ),
            ],
        ],
    },
    {
        "doc_id": "microservices_architecture",
        "filename": "microservices_architecture.pdf",
        "title": "AndesCloud Engineering — Microservices Architecture Standard (v2.4)",
        "pages": [
            [
                ("1. Approved Technology Stack", "Heading2"),
                (
                    "The standard backend stack at AndesCloud consists of Python 3.12 with FastAPI for REST APIs and "
                    "AI services, PostgreSQL 16 (with the pgvector extension for semantic workloads) as the primary "
                    "relational database, Redis 7 for distributed caching and optimistic locking, and Apache Kafka "
                    "as the asynchronous event bus between bounded contexts."
                ),
                ("2. Resilience, Rate Limiting, and Circuit Breakers", "Heading2"),
                (
                    "All public APIs are routed through the corporate API Gateway, which enforces a default rate limit "
                    "of 1,200 requests per minute per tenant using the Token Bucket algorithm. Enterprise plan customers "
                    "may request custom quotas of up to 6,000 requests per minute."
                ),
                (
                    "Synchronous calls between microservices must implement a Circuit Breaker pattern with a maximum "
                    "request timeout of 3 seconds. The circuit trips open after 5 consecutive failures (5xx responses "
                    "or timeouts) and remains open for 30 seconds before transitioning to half-open to probe downstream recovery."
                ),
            ],
            [
                ("3. Observability and Distributed Tracing", "Heading2"),
                (
                    "Every deployed service must be instrumented with OpenTelemetry to export distributed traces, "
                    "Prometheus metrics, and structured JSON logs. Each HTTP request must propagate the "
                    "X-Correlation-ID header to correlate events across microservices and Kafka topics."
                ),
                (
                    "Observability dashboards must track the four Golden Signals: latency (p50, p95, p99), traffic (RPS), "
                    "error rate (percentage of 5xx responses), and CPU/memory saturation. If the 5xx error rate exceeds "
                    "1% for 5 consecutive minutes, an automated PagerDuty alert fires to the owning team."
                ),
            ],
        ],
    },
    {
        "doc_id": "engineering_onboarding_guide",
        "filename": "engineering_onboarding_guide.pdf",
        "title": "AndesCloud Engineering — Onboarding & Development Workflow Guide (v1.9)",
        "pages": [
            [
                ("1. Git Workflow and Code Review", "Heading2"),
                (
                    "AndesCloud follows Trunk-Based Development with short-lived branches (maximum 2 days). Every "
                    "change merged into main requires a Pull Request (PR) approved by at least 2 engineers on the team, "
                    "including at least one CODEOWNER of the affected module."
                ),
                (
                    "The Continuous Integration (CI) pipeline enforces static linting with Ruff, static type checking "
                    "with Mypy, and a minimum unit test coverage of 80% on modified code. PRs exceeding 400 lines of "
                    "code must be split into incremental deliveries unless explicitly approved by a Tech Lead."
                ),
            ],
            [
                ("2. Progressive Canary Deployments and On-Call Rotation", "Heading2"),
                (
                    "Production releases follow an automated three-stage Canary strategy: initially 5% of traffic is "
                    "routed to the new release for 15 minutes; if error and latency metrics remain healthy, traffic "
                    "scales to 25% for 30 minutes; finally, the release is promoted to 100% of traffic. Any p95 "
                    "latency degradation above 15% automatically aborts the rollout."
                ),
                (
                    "On-call rotations run in weekly shifts from Monday to Monday. Newly hired engineers do not join "
                    "the primary rotation during their first 60 days; during that window they complete at least two "
                    "weeks of shadow on-call paired with a senior engineer. Each primary on-call week earns a "
                    "compensation bonus plus one additional day off the following month."
                ),
            ],
        ],
    },
    {
        "doc_id": "ml_operations_manual",
        "filename": "ml_operations_manual.pdf",
        "title": "AndesCloud Engineering — Machine Learning Operations Manual (MLOps v2.1)",
        "pages": [
            [
                ("1. Model Versioning and Reproducibility", "Heading2"),
                (
                    "All training runs, hyperparameters, validation metrics, and model artifacts must be logged in "
                    "MLflow Registry. Training datasets are versioned with DVC on immutable object storage to "
                    "guarantee exact reproducibility of every production model."
                ),
                ("2. Inference Latency Targets and Shadow Deployment", "Heading2"),
                (
                    "Online serving models must meet a p99 inference latency target under 180 milliseconds under peak "
                    "load. Before production promotion, every candidate model must run in shadow deployment mode for "
                    "at least 48 hours receiving mirrored live traffic without impacting user-facing responses."
                ),
            ],
            [
                ("3. Drift Monitoring and Automated Rollback", "Heading2"),
                (
                    "The MLOps monitoring pipeline computes the Population Stability Index (PSI) daily across critical "
                    "input features and prediction distributions. A PSI between 0.10 and 0.25 triggers a warning alert "
                    "for investigation; a PSI above 0.25 is classified as severe data drift and automatically triggers "
                    "a supervised retraining pipeline."
                ),
                (
                    "If a newly promoted model exhibits an inference error rate above 2% over a 10-minute window, or "
                    "if its p99 latency stays above 350 milliseconds, the orchestrator performs an automatic rollback "
                    "to the last stable Champion version registered in MLflow."
                ),
            ],
        ],
    },
]


EVAL_QUESTIONS: list[dict] = [
    {
        "id": "q01",
        "question": "How often must Customer Master Keys (CMKs) and application secrets be rotated?",
        "relevant_doc_ids": ["data_security_policy"],
        "relevant_pages": [{"doc_id": "data_security_policy", "page": 1}],
        "expected_facts": ["CMKs every 90 days", "external API keys and application secrets every 60 days"],
        "category": "numeric",
    },
    {
        "id": "q02",
        "question": "What is the initial response SLA for a P1 security incident, and when must the post-mortem be published?",
        "relevant_doc_ids": ["data_security_policy"],
        "relevant_pages": [{"doc_id": "data_security_policy", "page": 2}],
        "expected_facts": ["15-minute initial response SLA", "blameless post-mortem within 72 hours"],
        "category": "numeric",
    },
    {
        "id": "q03",
        "question": "How long are security audit logs retained and in what kind of storage?",
        "relevant_doc_ids": ["data_security_policy"],
        "relevant_pages": [{"doc_id": "data_security_policy", "page": 2}],
        "expected_facts": ["365 days", "immutable (WORM) storage", "SOC 2 Type II"],
        "category": "factual",
    },
    {
        "id": "q04",
        "question": "What is the default API Gateway rate limit per tenant and which algorithm is used?",
        "relevant_doc_ids": ["microservices_architecture"],
        "relevant_pages": [{"doc_id": "microservices_architecture", "page": 1}],
        "expected_facts": ["1,200 requests per minute per tenant", "Token Bucket algorithm"],
        "category": "factual",
    },
    {
        "id": "q05",
        "question": "How is the Circuit Breaker configured between microservices (timeout, failure threshold, and open duration)?",
        "relevant_doc_ids": ["microservices_architecture"],
        "relevant_pages": [{"doc_id": "microservices_architecture", "page": 1}],
        "expected_facts": ["3-second max timeout", "opens after 5 consecutive failures", "stays open for 30 seconds"],
        "category": "multi_detail",
    },
    {
        "id": "q06",
        "question": "Which HTTP header must be propagated for distributed tracing, and what 5xx error threshold triggers PagerDuty?",
        "relevant_doc_ids": ["microservices_architecture"],
        "relevant_pages": [{"doc_id": "microservices_architecture", "page": 2}],
        "expected_facts": ["X-Correlation-ID", "5xx error rate above 1% for 5 consecutive minutes"],
        "category": "multi_detail",
    },
    {
        "id": "q07",
        "question": "How many approvals are required for a Pull Request and what is the minimum CI unit test coverage?",
        "relevant_doc_ids": ["engineering_onboarding_guide"],
        "relevant_pages": [{"doc_id": "engineering_onboarding_guide", "page": 1}],
        "expected_facts": ["at least 2 engineers including one CODEOWNER", "minimum 80% unit test coverage"],
        "category": "procedural",
    },
    {
        "id": "q08",
        "question": "What are the percentage stages and durations of a Canary deployment before reaching 100%?",
        "relevant_doc_ids": ["engineering_onboarding_guide"],
        "relevant_pages": [{"doc_id": "engineering_onboarding_guide", "page": 2}],
        "expected_facts": ["5% for 15 minutes", "25% for 30 minutes", "then 100%"],
        "category": "procedural",
    },
    {
        "id": "q09",
        "question": "What is the p99 latency target for online inference models and how long must they run in shadow deployment?",
        "relevant_doc_ids": ["ml_operations_manual"],
        "relevant_pages": [{"doc_id": "ml_operations_manual", "page": 1}],
        "expected_facts": ["p99 latency under 180 milliseconds", "at least 48 hours in shadow deployment"],
        "category": "numeric",
    },
    {
        "id": "q10",
        "question": "What PSI threshold indicates severe data drift, and what conditions trigger an automatic MLflow rollback?",
        "relevant_doc_ids": ["ml_operations_manual"],
        "relevant_pages": [{"doc_id": "ml_operations_manual", "page": 2}],
        "expected_facts": ["PSI above 0.25", "inference error rate > 2% over 10 minutes or p99 latency > 350 ms"],
        "category": "multi_detail",
    },
]


def build_pdf(doc: dict, output_dir: Path) -> Path:
    """Build a multi-page PDF with ReportLab."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / doc["filename"]

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontSize=15,
        leading=20,
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=15,
        spaceAfter=10,
    )

    story = [Paragraph(doc["title"], title_style), Spacer(1, 0.3 * cm)]

    for page_idx, blocks in enumerate(doc["pages"]):
        if page_idx > 0:
            story.append(PageBreak())
        for block in blocks:
            if isinstance(block, tuple):
                text, style_name = block
                style = heading_style if style_name == "Heading2" else body_style
                story.append(Paragraph(text, style))
            else:
                story.append(Paragraph(block, body_style))

    pdf = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.2 * cm,
        bottomMargin=2.2 * cm,
        title=doc["title"],
        author="AndesCloud Engineering",
    )
    pdf.build(story)
    return pdf_path


def main() -> None:
    generated = [build_pdf(doc, PDF_DIR) for doc in DOCUMENTS]
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text(
        json.dumps(EVAL_QUESTIONS, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Generated {len(generated)} PDFs in {PDF_DIR}:")
    for path in generated:
        print(f"  - {path.name}")
    print(f"Evaluation dataset saved to {EVAL_PATH} ({len(EVAL_QUESTIONS)} questions).")


if __name__ == "__main__":
    main()
