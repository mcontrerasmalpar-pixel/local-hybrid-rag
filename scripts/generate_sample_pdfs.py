"""Genera PDFs técnicos realistas de ejemplo y el dataset de evaluación de 10 preguntas.

Ejecución:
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
        "doc_id": "politica_seguridad_datos",
        "filename": "politica_seguridad_datos.pdf",
        "title": "AndesCloud Ingeniería — Política de Seguridad y Privacidad de Datos (v3.2)",
        "pages": [
            [
                ("1. Clasificación y Cifrado de Datos", "Heading2"),
                (
                    "Todos los datos almacenados en los sistemas de producción de AndesCloud se clasifican en cuatro niveles: "
                    "Público, Interno, Confidencial y Restringido. Los datos clasificados como Confidenciales o Restringidos "
                    "deben cifrarse en reposo utilizando AES-256-GCM y en tránsito mediante TLS 1.3 como mínimo. "
                    "El uso de TLS 1.1 o versiones anteriores está estrictamente prohibido en cualquier entorno."
                ),
                (
                    "La gestión de claves criptográficas se centraliza en el servicio KMS corporativo. Las claves maestras "
                    "de cifrado (CMK) deben rotarse automáticamente cada 90 días, mientras que las claves de acceso a APIs "
                    "externas y secretos de aplicación deben rotarse cada 60 días mediante bóvedas automatizadas."
                ),
                ("2. Control de Acceso y Principio de Mínimo Privilegio", "Heading2"),
                (
                    "El acceso a bases de datos de producción se rige por Control de Acceso Basado en Roles (RBAC) y "
                    "autenticación multifactor (MFA) obligatoria con llaves FIDO2 o TOTP. Ningún ingeniero posee permisos "
                    "permanentes de escritura en producción; cualquier intervención requiere elevación temporal (Just-In-Time) "
                    "aprobada por un Tech Lead, con una duración máxima de 4 horas y registro completo de auditoría."
                ),
            ],
            [
                ("3. Retención de Logs y Eliminación Segura", "Heading2"),
                (
                    "Los registros de auditoría de seguridad (audit logs) se conservan durante 365 días en almacenamiento "
                    "inmutable (WORM) para cumplir con auditorías SOC 2 Tipo II. Los logs operativos de aplicación se "
                    "retienen durante 30 días en caliente y 90 días en archivo frío antes de su purga automática."
                ),
                (
                    "Ante una solicitud de derecho al olvido (GDPR o normativa local equivalente), el sistema debe completar "
                    "la anonimización o borrado lógico y físico en bases primarias dentro de un plazo máximo de 15 días hábiles, "
                    "y en copias de respaldo dentro de 30 días calendario."
                ),
                ("4. Respuesta ante Incidentes de Seguridad", "Heading2"),
                (
                    "Los incidentes de severidad P1 (fuga confirmada de datos Restringidos o compromiso de credenciales raíz) "
                    "tienen un SLA de respuesta inicial de 15 minutos las 24 horas del día, los 7 días de la semana. "
                    "El equipo de Respuesta a Incidentes (CSIRT) debe emitir una notificación preliminar al Comité de Seguridad "
                    "en menos de 2 horas y publicar un informe post-mortem sin culpables (blameless) dentro de las 72 horas "
                    "posteriores a la contención del incidente."
                ),
            ],
        ],
    },
    {
        "doc_id": "arquitectura_microservicios",
        "filename": "arquitectura_microservicios.pdf",
        "title": "AndesCloud Ingeniería — Estándar de Arquitectura de Microservicios (v2.4)",
        "pages": [
            [
                ("1. Stack Tecnológico Aprobado", "Heading2"),
                (
                    "El stack estándar para servicios backend en AndesCloud se compone de Python 3.12 con FastAPI para APIs "
                    "REST y servicios de IA, PostgreSQL 16 (con extensión pgvector para workloads semánticos) como base de datos "
                    "relacional principal, Redis 7 para caché distribuida y bloqueo optimista, y Apache Kafka como bus de "
                    "eventos asíncronos entre dominios acotados."
                ),
                ("2. Resiliencia, Rate Limiting y Circuit Breakers", "Heading2"),
                (
                    "Todas las APIs públicas pasan por el API Gateway corporativo, que aplica un límite de velocidad "
                    "(rate limiting) por defecto de 1,200 solicitudes por minuto por tenant usando el algoritmo Token Bucket. "
                    "Los clientes del plan Enterprise pueden solicitar cuotas personalizadas de hasta 6,000 solicitudes por minuto."
                ),
                (
                    "Las llamadas síncronas entre microservicios deben implementar un patrón Circuit Breaker con un timeout "
                    "máximo de 3 segundos por petición. El circuito se abre tras 5 fallos consecutivos (errores 5xx o timeouts) "
                    "y permanece en estado abierto durante 30 segundos antes de pasar a estado semi-abierto (half-open) para "
                    "probar la recuperación del servicio aguas abajo."
                ),
            ],
            [
                ("3. Observabilidad y Trazabilidad Distribuida", "Heading2"),
                (
                    "Todo servicio desplegado debe instrumentarse con OpenTelemetry para exportar trazas distribuidas, "
                    "métricas Prometheus y logs estructurados en formato JSON. Cada petición HTTP debe propagar la cabecera "
                    "X-Correlation-ID para correlacionar eventos a través de múltiples microservicios y colas de Kafka."
                ),
                (
                    "Los tableros de observabilidad deben monitorear obligatoriamente las cuatro señales doradas (Golden Signals): "
                    "latencia (p50, p95, p99), tráfico (RPS), tasa de errores (porcentaje de respuestas 5xx) y saturación de "
                    "CPU y memoria. Si la tasa de errores 5xx supera el 1% durante 5 minutos consecutivos, se dispara una alerta "
                    "automática en PagerDuty al equipo propietario del servicio."
                ),
            ],
        ],
    },
    {
        "doc_id": "guia_onboarding_ingenieria",
        "filename": "guia_onboarding_ingenieria.pdf",
        "title": "AndesCloud Ingeniería — Guía de Onboarding y Flujo de Desarrollo (v1.9)",
        "pages": [
            [
                ("1. Flujo de Trabajo con Git y Code Review", "Heading2"),
                (
                    "AndesCloud utiliza Trunk-Based Development con ramas de vida corta (máximo 2 días). Todo cambio en la "
                    "rama main requiere un Pull Request (PR) aprobado por al menos 2 ingenieros del equipo, siendo obligatorio "
                    "que uno de ellos sea propietario del código (CODEOWNER) del módulo afectado."
                ),
                (
                    "El pipeline de integración continua (CI) exige superar análisis estático con Ruff, verificación de tipos "
                    "con Mypy y alcanzar una cobertura mínima de pruebas unitarias del 80% en el código modificado. "
                    "Los PRs que superen las 400 líneas de código deben dividirse en entregas incrementales salvo autorización "
                    "explícita del Tech Lead."
                ),
            ],
            [
                ("2. Despliegues Progresivos (Canary) y Guardias On-Call", "Heading2"),
                (
                    "Los despliegues a producción siguen una estrategia Canary automatizada en tres etapas: inicialmente el "
                    "5% del tráfico se enruta a la nueva versión durante 15 minutos; si las métricas de error y latencia son "
                    "estables, el tráfico escala al 25% durante 30 minutos; finalmente se promueve al 100% del tráfico. "
                    "Cualquier degradación superior al 15% en la latencia p95 aborta el despliegue automáticamente."
                ),
                (
                    "La rotación de guardias on-call tiene turnos semanales de lunes a lunes. Los ingenieros de nuevo ingreso "
                    "no ingresan a la rotación principal durante sus primeros 60 días; durante ese periodo realizan al menos "
                    "dos semanas de guardia en modo sombra (shadow on-call) acompañados por un ingeniero senior. "
                    "Cada semana de guardia principal otorga un bono compensatorio y un día libre adicional al mes siguiente."
                ),
            ],
        ],
    },
    {
        "doc_id": "manual_operaciones_ml",
        "filename": "manual_operaciones_ml.pdf",
        "title": "AndesCloud Ingeniería — Manual de Operaciones de Machine Learning (MLOps v2.1)",
        "pages": [
            [
                ("1. Versionado de Modelos y Reproducibilidad", "Heading2"),
                (
                    "Todos los experimentos de entrenamiento, hiperparámetros, métricas de validación y artefactos de modelos "
                    "se registran obligatoriamente en MLflow Registry. Los conjuntos de datos de entrenamiento se versionan "
                    "con DVC sobre almacenamiento de objetos inmutable para garantizar la reproducibilidad exacta de cualquier "
                    "modelo desplegado en producción."
                ),
                ("2. Requisitos de Latencia y Despliegue de Inferencia", "Heading2"),
                (
                    "Los modelos de inferencia en línea (online serving) deben cumplir un objetivo de latencia p99 inferior "
                    "a 180 milisegundos bajo carga pico. Antes de pasar a producción, todo modelo candidato debe ejecutarse "
                    "en modo sombra (shadow deployment) durante al menos 48 horas recibiendo tráfico real espejado sin afectar "
                    "las respuestas al usuario final."
                ),
            ],
            [
                ("3. Monitoreo de Drift y Rollback Automático", "Heading2"),
                (
                    "El sistema de monitoreo de MLOps calcula diariamente el Índice de Estabilidad Poblacional (PSI) sobre "
                    "las variables de entrada críticas y la distribución de predicciones. Un PSI entre 0.10 y 0.25 genera una "
                    "alerta preventiva de revisión; un PSI superior a 0.25 se clasifica como data drift severo y dispara "
                    "automáticamente un pipeline de reentrenamiento supervisado."
                ),
                (
                    "Si un modelo recién promovido presenta una tasa de error de inferencia superior al 2% durante una ventana "
                    "de 10 minutos, o si su latencia p99 excede los 350 milisegundos de forma sostenida, el orquestador "
                    "ejecuta un rollback automático a la última versión estable marcada como Champion en MLflow."
                ),
            ],
        ],
    },
]


EVAL_QUESTIONS: list[dict] = [
    {
        "id": "q01",
        "question": "¿Cada cuántos días deben rotarse las claves maestras de cifrado (CMK) y los secretos de aplicación?",
        "relevant_doc_ids": ["politica_seguridad_datos"],
        "relevant_pages": [{"doc_id": "politica_seguridad_datos", "page": 1}],
        "expected_facts": ["CMK cada 90 días", "secretos de aplicación o claves de APIs externas cada 60 días"],
        "category": "numeric",
    },
    {
        "id": "q02",
        "question": "¿Cuál es el SLA de respuesta inicial para un incidente de seguridad P1 y en qué plazo debe publicarse el post-mortem?",
        "relevant_doc_ids": ["politica_seguridad_datos"],
        "relevant_pages": [{"doc_id": "politica_seguridad_datos", "page": 2}],
        "expected_facts": ["SLA inicial de 15 minutos", "post-mortem sin culpables en 72 horas"],
        "category": "numeric",
    },
    {
        "id": "q03",
        "question": "¿Durante cuánto tiempo se conservan los registros de auditoría de seguridad y bajo qué tipo de almacenamiento?",
        "relevant_doc_ids": ["politica_seguridad_datos"],
        "relevant_pages": [{"doc_id": "politica_seguridad_datos", "page": 2}],
        "expected_facts": ["365 días", "almacenamiento inmutable (WORM)", "SOC 2 Tipo II"],
        "category": "factual",
    },
    {
        "id": "q04",
        "question": "¿Cuál es el límite de rate limiting por defecto en el API Gateway y qué algoritmo se utiliza?",
        "relevant_doc_ids": ["arquitectura_microservicios"],
        "relevant_pages": [{"doc_id": "arquitectura_microservicios", "page": 1}],
        "expected_facts": ["1,200 solicitudes por minuto por tenant", "algoritmo Token Bucket"],
        "category": "factual",
    },
    {
        "id": "q05",
        "question": "¿Cómo está configurado el Circuit Breaker entre microservicios (fallos, timeout y tiempo abierto)?",
        "relevant_doc_ids": ["arquitectura_microservicios"],
        "relevant_pages": [{"doc_id": "arquitectura_microservicios", "page": 1}],
        "expected_facts": ["timeout máximo de 3 segundos", "se abre tras 5 fallos consecutivos", "permanece abierto 30 segundos"],
        "category": "multi_detail",
    },
    {
        "id": "q06",
        "question": "¿Qué cabecera HTTP debe propagarse para la trazabilidad distribuida y qué umbral de errores 5xx dispara PagerDuty?",
        "relevant_doc_ids": ["arquitectura_microservicios"],
        "relevant_pages": [{"doc_id": "arquitectura_microservicios", "page": 2}],
        "expected_facts": ["X-Correlation-ID", "tasa de errores 5xx superior al 1% durante 5 minutos consecutivos"],
        "category": "multi_detail",
    },
    {
        "id": "q07",
        "question": "¿Cuántas aprobaciones requiere un Pull Request y cuál es la cobertura mínima de pruebas unitarias exigida por CI?",
        "relevant_doc_ids": ["guia_onboarding_ingenieria"],
        "relevant_pages": [{"doc_id": "guia_onboarding_ingenieria", "page": 1}],
        "expected_facts": ["al menos 2 ingenieros (uno CODEOWNER)", "cobertura mínima del 80%"],
        "category": "procedural",
    },
    {
        "id": "q08",
        "question": "¿Cuáles son las etapas porcentuales del despliegue Canary y cuánto dura cada etapa antes de pasar al 100%?",
        "relevant_doc_ids": ["guia_onboarding_ingenieria"],
        "relevant_pages": [{"doc_id": "guia_onboarding_ingenieria", "page": 2}],
        "expected_facts": ["5% durante 15 minutos", "25% durante 30 minutos", "luego 100%"],
        "category": "procedural",
    },
    {
        "id": "q09",
        "question": "¿Cuál es el objetivo de latencia p99 para modelos en línea y cuánto tiempo deben correr en modo sombra antes de producción?",
        "relevant_doc_ids": ["manual_operaciones_ml"],
        "relevant_pages": [{"doc_id": "manual_operaciones_ml", "page": 1}],
        "expected_facts": ["latencia p99 inferior a 180 milisegundos", "48 horas en shadow deployment"],
        "category": "numeric",
    },
    {
        "id": "q10",
        "question": "¿Qué valor de PSI se considera data drift severo y qué condiciones disparan un rollback automático en MLflow?",
        "relevant_doc_ids": ["manual_operaciones_ml"],
        "relevant_pages": [{"doc_id": "manual_operaciones_ml", "page": 2}],
        "expected_facts": ["PSI superior a 0.25", "error de inferencia superior al 2% por 10 minutos o latencia p99 > 350 ms"],
        "category": "multi_detail",
    },
]


def build_pdf(doc: dict, output_dir: Path) -> Path:
    """Construye un PDF multipágina con ReportLab."""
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
        author="AndesCloud Ingeniería",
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
    print(f"Generados {len(generated)} PDFs en {PDF_DIR}:")
    for path in generated:
        print(f"  - {path.name}")
    print(f"Dataset de evaluación guardado en {EVAL_PATH} ({len(EVAL_QUESTIONS)} preguntas).")


if __name__ == "__main__":
    main()
