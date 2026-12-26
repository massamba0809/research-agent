# Autonomous Research Agent

Un petit agent de recherche que j'ai codé en Python, sans LangChain ni autre framework.
On lui pose une question, il fait un plan, cherche sur le web, garde les passages utiles
et écrit un rapport en Markdown avec ses sources.

Il utilise DeepSeek comme LLM, Tavily pour la recherche web et PostgreSQL pour sauvegarder les missions.
On peut s'en servir en ligne de commande ou avec une petite interface web.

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

## Interface web

Il y a aussi une interface en React. Il faut Node.js 20 ou plus.

```bash
cd frontend
npm install
npm run build
cd ..
research-agent web
```

Puis ouvrir http://localhost:8000. On peut lancer une mission, la suivre en direct,
la mettre en pause, la reprendre et lire le rapport.

Pour travailler sur l'interface, lancer `research-agent web` dans un terminal
et `npm run dev` dans `frontend/` dans un autre, puis ouvrir http://localhost:5173.

## À savoir

- Par défaut le modèle est `deepseek-flash`. On peut mettre `LLM_MODEL=deepseek-v4-pro` dans `.env`.
- Wikipedia bloque les robots sans contact. Pour y accéder, mettre un contact dans `HTTP_USER_AGENT`.

## Licence

Projet open source sous licence MIT, voir le fichier [LICENSE](LICENSE).
