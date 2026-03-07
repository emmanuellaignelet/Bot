# 5 Cas d'Usage Python en Production — 2025

> Recherche effectuée le 7 mars 2026. Sources : [weqtechnologies.com](https://weqtechnologies.com/real-world-applications-of-python-programming-in-2025-top-use-cases-examples/), [fastapi.tiangolo.com](https://fastapi.tiangolo.com/), [machinelearningmastery.com](https://machinelearningmastery.com/step-by-step-guide-to-deploying-machine-learning-models-with-fastapi-and-docker/), [evidentlyai.com](https://www.evidentlyai.com/blog/fastapi-tutorial), [dev.to](https://dev.to/neeraj-al/top-use-cases-of-python-in-2025-2ena)

---

## Cas 1 — API REST haute performance avec FastAPI

### Contexte
FastAPI s'impose en 2025 comme le standard de facto pour exposer des services Python en production. Utilisé par **Microsoft, Uber et Netflix**, son adoption est passée de 21 % (2021) à 29 % (2023) selon le Python Developers Survey.

### Extrait de code

```python
# main.py
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from functools import lru_cache
import uvicorn

app = FastAPI(title="Service Commandes", version="1.0.0")


class OrderRequest(BaseModel):
    product_id: int = Field(..., gt=0, description="ID du produit")
    quantity: int = Field(..., ge=1, le=1000)
    customer_email: str

class OrderResponse(BaseModel):
    order_id: str
    status: str
    total_price: float


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/orders", response_model=OrderResponse, status_code=201)
async def create_order(order: OrderRequest):
    # Validation automatique via Pydantic
    if order.product_id not in CATALOG:
        raise HTTPException(status_code=404, detail="Produit introuvable")

    price = CATALOG[order.product_id] * order.quantity
    order_id = generate_order_id()

    return OrderResponse(
        order_id=order_id,
        status="confirmed",
        total_price=price,
    )


# Lancement : uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

**Déploiement Docker :**
```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

### Avantages
- **Performance** : basé sur ASGI/Starlette, rivalise avec Node.js et Go pour les I/O bound workloads
- **Validation automatique** : Pydantic valide et sérialise les données sans code boilerplate
- **Documentation intégrée** : Swagger UI disponible à `/docs` sans configuration
- **Typage natif** : les annotations Python 3.10+ servent de contrat d'API
- **Async natif** : gestion efficace de milliers de connexions simultanées

### Inconvénients
- **CPU-bound limité** : les tâches intensives (calcul, ML) doivent être déléguées à des workers (Celery, Ray)
- **Écosystème moins mature** que Django (pas d'ORM intégré, pas d'admin)
- **Courbe d'apprentissage** autour de l'async/await pour les débutants
- **Gestion d'état** : stateless par nature, nécessite Redis ou une base externe pour la session

---

## Cas 2 — Déploiement de modèles Machine Learning

### Contexte
Python est le langage de référence pour l'entraînement et le serving de modèles ML (scikit-learn, PyTorch, TensorFlow). En 2025, le pattern dominant est : **entraînement → sérialisation → API FastAPI → conteneur Docker**.

### Extrait de code

```python
# train.py — Entraînement et sauvegarde du modèle
import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def train_churn_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=200, max_depth=4)),
    ])
    pipeline.fit(X_train, y_train)
    print(f"Accuracy: {pipeline.score(X_test, y_test):.3f}")
    joblib.dump(pipeline, "churn_model_v1.joblib")
    return pipeline


# serve.py — Exposition via FastAPI
from fastapi import FastAPI
from pydantic import BaseModel
import joblib, numpy as np

app = FastAPI()
MODEL = joblib.load("churn_model_v1.joblib")  # chargé une seule fois au démarrage


class CustomerFeatures(BaseModel):
    tenure_months: float
    monthly_charges: float
    total_charges: float
    num_products: int
    has_support_calls: bool


@app.post("/predict/churn")
async def predict_churn(features: CustomerFeatures):
    X = np.array([[
        features.tenure_months,
        features.monthly_charges,
        features.total_charges,
        features.num_products,
        int(features.has_support_calls),
    ]])
    proba = MODEL.predict_proba(X)[0][1]
    return {
        "churn_probability": round(float(proba), 4),
        "risk_level": "high" if proba > 0.7 else "medium" if proba > 0.4 else "low",
    }
```

### Avantages
- **Écosystème complet** : scikit-learn, PyTorch, XGBoost, Hugging Face — tout s'intègre naturellement
- **Itération rapide** : notebooks Jupyter → script de prod avec peu de friction
- **MLflow / W&B** : tracking des expériences et versioning des modèles en production
- **Compatibilité cloud** : AWS SageMaker, GCP Vertex AI, Azure ML — tous supportent Python nativement

### Inconvénients
- **Latence** : les modèles lourds (LLMs, transformers) nécessitent GPU et peuvent dépasser les SLAs REST
- **Drift** : sans monitoring (Evidently AI, Arize), les modèles se dégradent silencieusement en prod
- **Reproductibilité** : gestion des dépendances (numpy, CUDA versions) complexe sans outil dédié
- **Consommation mémoire** : charger plusieurs gros modèles en parallèle peut saturer le pod Kubernetes

---

## Cas 3 — Pipelines de données avec Apache Airflow

### Contexte
L'orchestration de pipelines ETL/ELT est un cas d'usage majeur de Python en entreprise. **Apache Airflow** (écrit en Python, DAGs en Python) s'est imposé comme standard, concurrent à **Prefect** et **Dagster**.

### Extrait de code

```python
# dags/sales_etl_pipeline.py
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook
import pandas as pd
import requests

DEFAULT_ARGS = {
    "owner": "data-team",
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
    "email": ["data-alerts@company.com"],
}

def extract_sales_data(execution_date, **kwargs):
    """Extraction depuis l'API source."""
    response = requests.get(
        "https://api.erp.internal/sales",
        params={"date": execution_date.strftime("%Y-%m-%d")},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()["records"]
    # Passage à la tâche suivante via XCom
    kwargs["ti"].xcom_push(key="raw_records", value=data)


def transform_sales_data(**kwargs):
    """Nettoyage et enrichissement."""
    raw = kwargs["ti"].xcom_pull(key="raw_records", task_ids="extract")
    df = pd.DataFrame(raw)

    # Nettoyage
    df = df.dropna(subset=["amount", "customer_id"])
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df[df["amount"] > 0]

    # Enrichissement
    df["revenue_category"] = pd.cut(
        df["amount"],
        bins=[0, 100, 1000, float("inf")],
        labels=["small", "medium", "large"],
    )
    kwargs["ti"].xcom_push(key="clean_df", value=df.to_json())


def load_to_warehouse(**kwargs):
    """Chargement dans PostgreSQL."""
    import io
    raw_json = kwargs["ti"].xcom_pull(key="clean_df", task_ids="transform")
    df = pd.read_json(io.StringIO(raw_json))

    hook = PostgresHook(postgres_conn_id="warehouse_prod")
    engine = hook.get_sqlalchemy_engine()
    df.to_sql("sales_daily", engine, if_exists="append", index=False, method="multi")


with DAG(
    dag_id="sales_etl_daily",
    default_args=DEFAULT_ARGS,
    schedule_interval="0 6 * * *",   # Chaque jour à 6h UTC
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["sales", "etl"],
) as dag:
    extract = PythonOperator(task_id="extract", python_callable=extract_sales_data)
    transform = PythonOperator(task_id="transform", python_callable=transform_sales_data)
    load = PythonOperator(task_id="load", python_callable=load_to_warehouse)

    extract >> transform >> load
```

### Avantages
- **Infrastructure as Code** : les DAGs sont versionnés dans Git comme du code métier
- **Observabilité** : UI Airflow offre logs, métriques, SLA tracking et alerting natifs
- **Extensibilité** : +1000 providers (AWS, GCP, Snowflake, dbt, Spark…)
- **Retry automatique** : gestion fine des erreurs transitoires sans code ad hoc

### Inconvénients
- **Complexité opérationnelle** : Airflow lui-même nécessite PostgreSQL, Redis, workers Celery — lourd à opérer
- **XCom limité** : le passage de données entre tâches via XCom est peu adapté aux grands volumes (>1 Go)
- **Debugging difficile** : tracer un bug dans un DAG distribué peut être chronophage
- **Latence minimale** : pas adapté au streaming temps réel (voir Apache Kafka + Faust pour ce besoin)

---

## Cas 4 — Automatisation & scripting DevOps

### Contexte
Python remplace massivement Bash dans les équipes DevOps pour la lisibilité, la testabilité et la richesse des bibliothèques. Gestion d'infrastructure cloud, CI/CD, monitoring, alerting — tout peut être scripté en Python.

### Extrait de code

```python
# infra/auto_scale_check.py
"""
Script de surveillance : alerte si un pod Kubernetes est en CrashLoopBackOff
et tente un redémarrage automatique avec rollback.
"""
import sys
import logging
from datetime import datetime, timezone
from kubernetes import client, config
from slack_sdk import WebClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def get_crashloop_pods(namespace: str) -> list[dict]:
    config.load_incluster_config()  # ou load_kube_config() en local
    v1 = client.CoreV1Api()
    pods = v1.list_namespaced_pod(namespace=namespace)
    failing = []
    for pod in pods.items:
        for cs in pod.status.container_statuses or []:
            if cs.state.waiting and cs.state.waiting.reason == "CrashLoopBackOff":
                failing.append({
                    "name": pod.metadata.name,
                    "container": cs.name,
                    "restarts": cs.restart_count,
                })
    return failing


def restart_deployment(name: str, namespace: str):
    apps_v1 = client.AppsV1Api()
    now = datetime.now(timezone.utc).isoformat()
    patch = {
        "spec": {
            "template": {
                "metadata": {
                    "annotations": {"kubectl.kubernetes.io/restartedAt": now}
                }
            }
        }
    }
    apps_v1.patch_namespaced_deployment(name=name, namespace=namespace, body=patch)
    log.info(f"Redémarrage déclenché : {name}")


def notify_slack(pods: list[dict], slack_token: str, channel: str):
    client_slack = WebClient(token=slack_token)
    msg = "\n".join(
        f"• `{p['name']}` ({p['container']}) — {p['restarts']} redémarrages"
        for p in pods
    )
    client_slack.chat_postMessage(
        channel=channel,
        text=f":rotating_light: *CrashLoopBackOff détecté*\n{msg}",
    )


if __name__ == "__main__":
    NAMESPACE = "production"
    failing_pods = get_crashloop_pods(NAMESPACE)

    if failing_pods:
        log.warning(f"{len(failing_pods)} pod(s) en échec")
        notify_slack(failing_pods, slack_token="xoxb-...", channel="#alerts-prod")
        for pod in failing_pods:
            deploy_name = pod["name"].rsplit("-", 2)[0]  # convention de nommage
            restart_deployment(deploy_name, NAMESPACE)
    else:
        log.info("Tous les pods sont sains")
```

### Avantages
- **Lisibilité** : code maintenable par toute l'équipe, pas seulement les experts Bash
- **Testabilité** : les fonctions Python se testent avec pytest — impossible en Bash natif
- **Richesse des SDK** : boto3 (AWS), google-cloud, kubernetes, azure-sdk couvrent tous les besoins cloud
- **Gestion d'erreurs** : exceptions typées, logging structuré, retry patterns robustes

### Inconvénients
- **Temps de démarrage** : Python est plus lent à démarrer qu'un script shell pour de très courtes tâches
- **Dépendances** : gestion des virtualenvs ou conteneurs nécessaire pour éviter les conflits
- **Permissions** : les scripts d'infra exécutés en prod nécessitent une gestion rigoureuse des secrets (Vault, AWS Secrets Manager)
- **Overhead packaging** : distribuer un script Python à une équipe ops nécessite plus de travail qu'un binaire Go

---

## Cas 5 — Applications LLM / IA Générative avec LangChain

### Contexte
2025 marque la maturité des applications LLM en production. Python, via **LangChain**, **LlamaIndex** et les SDKs officiels (OpenAI, Anthropic), est le langage dominant pour construire des agents IA, des systèmes RAG (Retrieval-Augmented Generation) et des pipelines de traitement de documents.

### Extrait de code

```python
# rag_support_bot.py
"""
Bot de support client avec RAG :
  - Indexation de la documentation interne (PDF, Confluence)
  - Réponses basées sur les documents + historique de conversation
"""
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader
from fastapi import FastAPI
from pydantic import BaseModel

# --- Indexation (à faire une fois, ou via un pipeline Airflow) ---
def build_vectorstore(docs_path: str) -> Chroma:
    loader = DirectoryLoader(docs_path, glob="**/*.md")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory="./chroma_db",
    )
    vectorstore.persist()
    return vectorstore


# --- Serving ---
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ),
)

llm = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.2, max_tokens=1024)

memory = ConversationBufferWindowMemory(
    memory_key="chat_history",
    return_messages=True,
    k=10,  # Garder les 10 derniers tours
)

chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
    memory=memory,
    verbose=False,
)

# --- API FastAPI ---
app = FastAPI(title="Support Bot RAG")


class ChatRequest(BaseModel):
    session_id: str
    question: str

class ChatResponse(BaseModel):
    answer: str
    source_documents: list[str]


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    result = chain.invoke({"question": request.question})
    sources = list({
        doc.metadata.get("source", "inconnu")
        for doc in result.get("source_documents", [])
    })
    return ChatResponse(answer=result["answer"], source_documents=sources)


@app.delete("/chat/{session_id}")
async def clear_session(session_id: str):
    memory.clear()
    return {"status": "session cleared"}
```

**Évaluation de la qualité des réponses :**
```python
# eval/rag_eval.py — Évaluation automatique avec RAGAS
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from datasets import Dataset

test_cases = Dataset.from_dict({
    "question": ["Comment réinitialiser mon mot de passe ?", "Quels sont les délais de livraison ?"],
    "answer": [bot_answers[0], bot_answers[1]],
    "contexts": [retrieved_docs[0], retrieved_docs[1]],
    "ground_truth": ["Allez dans Paramètres > Sécurité...", "3 à 5 jours ouvrés..."],
})

results = evaluate(test_cases, metrics=[faithfulness, answer_relevancy, context_recall])
print(results)  # faithfulness: 0.91 | answer_relevancy: 0.87 | context_recall: 0.83
```

### Avantages
- **Time-to-market rapide** : LangChain/LlamaIndex abstraient l'orchestration complexe des LLMs
- **RAG = hallucinations réduites** : le modèle répond sur des documents vérifiés, pas de mémoire paramétrée
- **Streaming natif** : FastAPI + `StreamingResponse` permet les réponses token par token
- **Évaluation quantifiable** : frameworks comme RAGAS mesurent la qualité des réponses en CI/CD

### Inconvénients
- **Coût** : les appels API LLM (OpenAI, Anthropic) s'accumulent vite en production (surveiller avec LangSmith)
- **Latence** : une requête RAG (embedding + retrieval + LLM) peut prendre 2–5 secondes sans optimisation
- **Instabilité des abstractions** : LangChain publie des breaking changes fréquents — veiller au versioning strict
- **Chunking délicat** : une mauvaise stratégie de découpage des documents dégrade fortement la qualité du RAG
- **Données sensibles** : attention à ne pas envoyer de PII vers des APIs tierces sans contrat DPA

---

## Récapitulatif comparatif

| Cas d'usage | Maturité | Complexité opérationnelle | Coût infrastructure | Popularité 2025 |
|---|---|---|---|---|
| API REST (FastAPI) | ★★★★★ | Faible | Faible | Très haute |
| ML Serving (sklearn/PyTorch) | ★★★★★ | Moyenne | Moyenne–Haute | Haute |
| Pipelines ETL (Airflow) | ★★★★☆ | Haute | Moyenne | Haute |
| Automatisation DevOps | ★★★★★ | Faible | Faible | Très haute |
| Applications LLM / RAG | ★★★☆☆ | Moyenne | Haute | En forte croissance |

---

*Sources :*
- [Real-World Applications of Python in 2025 — weqtechnologies.com](https://weqtechnologies.com/real-world-applications-of-python-programming-in-2025-top-use-cases-examples/)
- [FastAPI Official Documentation](https://fastapi.tiangolo.com/)
- [Deploying ML Models with FastAPI and Docker — MachineLearningMastery](https://machinelearningmastery.com/step-by-step-guide-to-deploying-machine-learning-models-with-fastapi-and-docker/)
- [ML serving and monitoring with FastAPI and Evidently — EvidentlyAI](https://www.evidentlyai.com/blog/fastapi-tutorial)
- [Top Use Cases of Python in 2025 — DEV Community](https://dev.to/neeraj-al/top-use-cases-of-python-in-2025-2ena)
- [Using FastAPI for Building ML-Powered Web Apps — KDnuggets](https://www.kdnuggets.com/using-fastapi-for-building-ml-powered-web-apps)
- [Top 6 Python Use Cases Enterprises Should Consider — MindInventory](https://www.mindinventory.com/blog/python-use-cases/)
