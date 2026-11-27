# Autonomous Research Agent

Un petit agent de recherche que j'ai codé en Python, sans LangChain ni autre framework.
On lui pose une question, il fait un plan, cherche sur le web, garde les passages utiles
et écrit un rapport en Markdown avec ses sources.

Il utilise DeepSeek comme LLM, Tavily pour la recherche web et PostgreSQL pour sauvegarder les missions.

## Installation

Il faut Python 3.11 ou plus et PostgreSQL 15.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Ensuite, mettre ses clés `DEEPSEEK_API_KEY` et `TAVILY_API_KEY` dans le fichier `.env`.

## Base de données

À faire une seule fois :

```bash
brew services start postgresql@15
psql -d postgres -c "CREATE ROLE research LOGIN PASSWORD 'research_dev_password';"
psql -d postgres -c "CREATE DATABASE research_agent OWNER research;"
alembic upgrade head
```

Pour vérifier que ça marche : `research-agent check-db`

## Utilisation

```bash
research-agent run "Compare RAG et GraphRAG"
```

Le rapport est écrit dans le dossier `reports/`.

Les autres commandes :

- `research-agent resume <id>` : reprendre une mission arrêtée avec Ctrl+C
- `research-agent history` : voir les missions
- `research-agent status <id>` : voir où en est une mission
- `research-agent show <id>` : voir le détail (plan, preuves, sources)
- `research-agent report <id>` : refaire le rapport sans rappeler le LLM
- `research-agent ask "<question>"` : version simple, sans plan ni sauvegarde
- `research-agent llm-check` : tester la clé DeepSeek

Pour l'`<id>`, les 8 premiers caractères suffisent.

## Tests

```bash
pytest -m "not integration"   # sans base de données
pytest                        # avec la base
pytest -m live                # avec les vraies API (coûte un peu)
```

## À savoir

- Par défaut le modèle est `deepseek-flash`. On peut mettre `LLM_MODEL=deepseek-v4-pro` dans `.env`.
- Wikipedia bloque les robots sans contact. Pour y accéder, mettre un contact dans `HTTP_USER_AGENT`.
