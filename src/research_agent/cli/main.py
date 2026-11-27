import asyncio
import logging
from pathlib import Path

import httpx
import typer

from research_agent.cli.display import (
    afficher_details,
    afficher_evenement,
    afficher_historique,
    afficher_resume_agent,
    afficher_resume_mission,
    afficher_statut,
    id_court,
)
from research_agent.config import Settings, lire_config
from research_agent.core.agent_loop import AgentLimits, AgentRunResult, lancer_boucle_agent
from research_agent.core.exceptions import ResearchAgentError
from research_agent.core.orchestrator import (
    MissionResult,
    lancer_mission,
    preparer_donnees_rapport,
    reprendre_mission,
)
from research_agent.llm.base import LLMClient, Message
from research_agent.llm.factory import creer_client_llm
from research_agent.persistence.database import fermer_connexions, verifier_connexion
from research_agent.persistence.repositories import (
    MissionStore,
    SavedMission,
    charger_evenements,
    enregistrer_chemin_rapport,
    lister_missions,
    trouver_id_mission,
)
from research_agent.reporting.report_generator import (
    REPORTS_DIR,
    construire_rapport,
    ecrire_rapport,
    rapport_possible,
)
from research_agent.research.engine import ResearchSession, creer_registre_recherche
from research_agent.tools.registry import creer_registre_par_defaut
from research_agent.tools.search.factory import creer_fournisseur_recherche

# application en ligne de commande
app = typer.Typer(help="Autonomous Research Agent — agent de recherche autonome.")
LOG_FILE = Path("logs/agent.log")


# réglages communs à toutes les commandes, comme les logs
@app.callback()
def main() -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s : %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


# lance une fonction async et gère les erreurs proprement
def executer_async(coroutine, store: MissionStore | None = None):
    try:
        return asyncio.run(_avec_fermeture_connexions(coroutine))
    # si on fait ctrl+c la mission reste en pause
    except KeyboardInterrupt:
        typer.secho("\nInterrompu.", fg=typer.colors.YELLOW)
        if store is not None and store.mission_id:
            typer.echo(f"Mission sauvegardée en PAUSED. Reprendre : "
                       f"research-agent resume {id_court(store.mission_id)}")
        raise typer.Exit(code=130)
    except ResearchAgentError as error:
        typer.secho(f"Erreur : {error}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


# on ferme toujours les connexions à la base à la fin
async def _avec_fermeture_connexions(coroutine):
    try:
        return await coroutine
    finally:
        await fermer_connexions()


# crée le client llm, le client http et la session de recherche
def creer_dependances_cli(settings: Settings) -> tuple[LLMClient, httpx.AsyncClient, ResearchSession]:
    llm = creer_client_llm(settings)
    http_client = httpx.AsyncClient(timeout=settings.http_timeout_seconds)
    provider = creer_fournisseur_recherche(settings, http_client)
    research = ResearchSession(provider, http_client, user_agent=settings.http_user_agent)
    return llm, http_client, research


# ferme les clients ouverts
async def fermer_dependances_cli(llm: LLMClient, http_client: httpx.AsyncClient) -> None:
    await llm.aclose()
    await http_client.aclose()


# affiche le résumé et sort avec une erreur si ça a échoué
def terminer_commande(result: MissionResult) -> None:
    afficher_resume_mission(result)
    if result.status != "COMPLETED":
        raise typer.Exit(code=1)


@app.command("run", help="Exécute une mission complète (sauvegardée dans PostgreSQL).")
def run(mission: str = typer.Argument(..., help="La mission de recherche en langage naturel.")) -> None:
    settings = lire_config()
    store = MissionStore()
    terminer_commande(executer_async(_run(mission, settings, store), store=store))


async def _run(mission: str, settings: Settings, store: MissionStore) -> MissionResult:
    limits = AgentLimits.depuis_config(settings)
    await verifier_connexion()
    typer.secho(f"Objectif : {mission}", bold=True)
    typer.echo(f"Budget : {limits.max_iterations} itérations "
               f"({settings.max_iterations_per_task}/étape max), {limits.max_searches} recherches, "
               f"{limits.max_total_tokens} tokens, {limits.max_cost_usd}$, {limits.timeout_seconds}s\n")

    llm, http_client, research = creer_dependances_cli(settings)
    try:
        return await lancer_mission(mission, llm, creer_registre_recherche(research), limits,
                                    max_iterations_per_task=settings.max_iterations_per_task,
                                    max_evaluations=settings.max_evaluations,
                                    handlers=[afficher_evenement], research=research, store=store,
                                    reports_dir=REPORTS_DIR)
    finally:
        await fermer_dependances_cli(llm, http_client)


# commande pour reprendre une mission en pause
@app.command("resume", help="Reprend une mission interrompue là où elle s'était arrêtée.")
def resume(mission_id: str = typer.Argument(..., help="Identifiant (ou ses 8 premiers caractères).")) -> None:
    settings = lire_config()
    store = MissionStore()
    terminer_commande(executer_async(_resume(mission_id, settings, store), store=store))


# recharge la mission depuis la base puis la continue
async def _resume(mission_id: str, settings: Settings, store: MissionStore) -> MissionResult:
    saved = await store.charger_mission(await trouver_id_mission(mission_id))
    afficher_statut(saved)
    if saved.missing_artifacts:
        typer.secho("Les sources concernées ne pourront pas servir à de nouvelles preuves.",
                    fg=typer.colors.YELLOW)
    typer.echo("")

    llm, http_client, research = creer_dependances_cli(settings)
    try:
        # on remet les sources et les preuves déjà trouvées
        research.restaurer(saved.sources, saved.evidence, saved.page_texts, saved.search_queries)
        return await reprendre_mission(saved.state, llm, creer_registre_recherche(research),
                                       handlers=[afficher_evenement], research=research, store=store,
                                       reports_dir=REPORTS_DIR)
    finally:
        await fermer_dependances_cli(llm, http_client)


# commande pour voir l'historique des missions
@app.command("history", help="Liste les missions, de la plus récente à la plus ancienne.")
def history(limit: int = typer.Option(20, help="Nombre de missions affichées.")) -> None:
    afficher_historique(executer_async(lister_missions(limit)))


# commande pour voir l'état d'une mission
@app.command("status", help="État, progression et consommation d'une mission.")
def status(mission_id: str = typer.Argument(..., help="Identifiant (ou ses 8 premiers caractères).")) -> None:
    afficher_statut(executer_async(_charger(mission_id)))


# commande pour voir tous les détails d'une mission
@app.command("show", help="Détails d'une mission : plan, résultats, preuves, sources, réponse finale.")
def show(
    mission_id: str = typer.Argument(..., help="Identifiant (ou ses 8 premiers caractères)."),
    events: int = typer.Option(0, help="Afficher aussi les N derniers événements."),
) -> None:
    saved, derniers_evenements = executer_async(_show(mission_id, events))
    afficher_details(saved, derniers_evenements)


# charge la mission et ses derniers événements si demandé
async def _show(mission_id: str, nombre_evenements: int):
    saved = await _charger(mission_id)
    evenements = []
    if nombre_evenements:
        evenements = await charger_evenements(saved.state.mission_id, nombre_evenements)
    return saved, evenements


# commande pour refaire le rapport sans appeler le llm
@app.command("report", help="(Ré)génère le rapport Markdown d'une mission depuis la base (aucun appel au LLM).")
def report(
    mission_id: str = typer.Argument(..., help="Identifiant (ou ses 8 premiers caractères)."),
    afficher: bool = typer.Option(False, "--afficher", help="Affiche aussi le rapport dans le terminal."),
) -> None:
    chemin, markdown = executer_async(_report(mission_id))
    if afficher:
        typer.echo(markdown)
    typer.secho(f"Rapport écrit : {chemin}", fg=typer.colors.GREEN)


# construit le rapport à partir de ce qui est en base
async def _report(mission_id: str) -> tuple[Path, str]:
    saved = await _charger(mission_id)
    if saved.state.plan is None:
        raise ResearchAgentError("Pas de rapport possible : la mission n'a pas encore de plan.")
    donnees = preparer_donnees_rapport(saved.state, saved.sources, saved.evidence)
    if not rapport_possible(donnees):
        raise ResearchAgentError("Pas de rapport possible : aucune étape terminée ni preuve collectée.")
    markdown = construire_rapport(donnees)
    chemin = ecrire_rapport(markdown, donnees, REPORTS_DIR)
    await enregistrer_chemin_rapport(saved.state.mission_id, str(chemin))
    return chemin, markdown


# retrouve une mission avec le début de son id
async def _charger(mission_id: str) -> SavedMission:
    return await MissionStore().charger_mission(await trouver_id_mission(mission_id))


# commande pour tester la connexion à la base
@app.command("check-db", help="Vérifie que PostgreSQL est joignable.")
def check_db() -> None:
    version = executer_async(verifier_connexion())
    typer.secho(f"Connexion OK : {version}", fg=typer.colors.GREEN)


# commande pour tester le llm avec un petit message
@app.command("llm-check", help="Envoie un court message au LLM configuré et affiche la consommation.")
def llm_check() -> None:
    executer_async(_llm_check())
    typer.secho("LLM opérationnel", fg=typer.colors.GREEN)


# envoie un message court et affiche le coût
async def _llm_check() -> None:
    client = creer_client_llm()
    try:
        typer.echo(f"Fournisseur : {client.provider_name} | modèle : {client.model}")
        response = await client.chat(
            [Message(role="user", content="Présente-toi en une phrase.")], max_output_tokens=60)
        typer.echo(f"Réponse : {response.content}")
        cout = client.estimer_cout(response.usage)
        cout_texte = f"{cout:.6f} $" if cout is not None else "inconnu"
        typer.echo(f"Tokens : {response.usage.input_tokens} entrée / "
                   f"{response.usage.output_tokens} sortie | coût estimé max : {cout_texte}")
    finally:
        await client.aclose()


# commande pour poser une question simple à l'agent
@app.command("ask", help="Agent minimal (phase 4) : boucle LLM + calculatrice, sans plan ni sauvegarde.")
def ask(
    question: str = typer.Argument(..., help="La question ou l'instruction pour l'agent."),
    max_iterations: int = typer.Option(None, help="Remplace MAX_ITERATIONS de .env."),
) -> None:
    settings = lire_config()
    limits = AgentLimits.depuis_config(settings)
    if max_iterations is not None:
        limits.max_iterations = max_iterations
    result = executer_async(_ask(question, settings, limits))
    afficher_resume_agent(result)
    if result.status != "COMPLETED":
        raise typer.Exit(code=1)


# lance la boucle de l'agent avec la calculatrice
async def _ask(question: str, settings: Settings, limits: AgentLimits) -> AgentRunResult:
    client = creer_client_llm(settings)
    try:
        typer.secho(f"Objectif : {question}", bold=True)
        typer.echo(f"Modèle : {client.provider_name}/{client.model}\n")
        return await lancer_boucle_agent(question, client, creer_registre_par_defaut(), limits,
                                         handlers=[afficher_evenement])
    finally:
        await client.aclose()


if __name__ == "__main__":
    app()
