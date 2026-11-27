import uuid

import typer

from research_agent.core.agent_loop import AgentRunResult
from research_agent.core.events import AgentEvent, EventType
from research_agent.core.orchestrator import MissionResult
from research_agent.core.state import StepStatus
from research_agent.persistence.repositories import MissionSummary, SavedMission

# symboles et couleurs pour l'affichage dans le terminal
STEP_SYMBOLS = {"DONE": "[ok]", "FAILED": "[x]", "SKIPPED": "[-]", "RUNNING": "[>]", "PENDING": "[ ]"}
STATUS_COLORS = {"COMPLETED": typer.colors.GREEN, "FAILED": typer.colors.RED,
                 "CANCELLED": typer.colors.RED, "PAUSED": typer.colors.YELLOW}


def milliers(number: int) -> str:
    return f"{number:,}".replace(",", " ")


def id_court(mission_id: uuid.UUID | str | None) -> str:
    if not mission_id:
        return "?"
    return str(mission_id)[:8]


# affiche le coût ou un texte si on ne le connaît pas
def formater_cout(cout: float | None, decimales: int, si_inconnu: str) -> str:
    if cout is None:
        return si_inconnu
    return f"{cout:.{decimales}f}$"


# coupe un texte trop long
def raccourcir(texte: str, longueur_max: int) -> str:
    if len(texte) <= longueur_max:
        return texte
    return texte[:longueur_max] + "…"


# compte les sources qui ont un des statuts donnés
def compter_sources(sources: list, statuts: list[str]) -> int:
    nombre = 0
    for source in sources:
        if source.fetch_status in statuts:
            nombre = nombre + 1
    return nombre


# transforme un événement en ligne de texte à afficher
def formater_evenement(event: AgentEvent) -> str | None:
    p = event.payload
    # on décale un peu les lignes qui viennent d'une étape
    decalage = ""
    if event.task_id:
        decalage = "   "

    if event.type == EventType.MISSION_STARTED:
        if not p["mission_id"]:
            return None
        action = "démarrée"
        if p["resumed"]:
            action = "reprise"
        return f"Mission {id_court(p['mission_id'])} {action}"

    if event.type == EventType.PLAN_CREATED:
        lignes = ["Plan :"]
        for tache in p["tasks"]:
            dependances = ""
            if tache["depends_on"]:
                dependances = f"  (après {', '.join(tache['depends_on'])})"
            lignes.append(f"  {tache['id']}. {tache['description']}{dependances}")
        return "\n".join(lignes) + "\n"

    if event.type == EventType.TASK_STARTED:
        return f"> Étape {p['task_id']} : {p['description']}"

    if event.type == EventType.TASK_FINISHED:
        symbole = "[x]"
        if p["status"] == "DONE":
            symbole = "[ok]"
        detail = ""
        if p["error"]:
            detail = f" — {p['error']}"
        return f"{symbole} Étape {p['task_id']} {p['status']}{detail}\n"

    if event.type == EventType.STATUS_CHANGED:
        if event.task_id:
            return None
        return f"[statut] {p['from']} → {p['to']}"

    if event.type == EventType.ITERATION_STARTED:
        return f"{decalage}-- Itération {p['iteration']}/{p['max_iterations']}"

    if event.type == EventType.TOOL_CALL:
        return f"{decalage}   outil : {p['tool']}({p['arguments']})"

    if event.type == EventType.TOOL_RESULT:
        if p["success"]:
            return f"{decalage}   ok : {p['output'][:200]}"
        return f"{decalage}   échec : {p['error_type']} : {p['error']}"

    if event.type == EventType.LLM_RESPONSE and p["tool_calls"] == 0:
        return f"{decalage}   réponse du LLM ({p['output_tokens']} tokens)"

    if event.type == EventType.LIMIT_REACHED:
        return f"{decalage}STOP : {p['message']}"

    if event.type == EventType.CONTEXT_COMPACTED:
        return f"{decalage}   contexte allégé ({milliers(p['chars_saved'])} caractères retirés)"

    if event.type == EventType.EVALUATION_DONE:
        return formater_evaluation(p)

    if event.type == EventType.REPORT_WRITTEN:
        return f"Rapport écrit : {p['path']}"

    # les autres événements ne sont pas affichés
    return None


def formater_evaluation(p: dict) -> str:
    if "error" in p:
        return f"Évaluation : {p['error']}\n"
    if p["is_sufficient"]:
        verdict = "mission couverte"
    else:
        verdict = "couverture insuffisante"
    lignes = [f"Évaluation : {verdict} (score {p['coverage_score']}/10)"]
    for lacune in p["gaps"]:
        lignes.append(f"   - lacune : {lacune}")
    for tache in p["new_tasks"]:
        lignes.append(f"   + étape ajoutée {tache['id']} : {tache['description']}")
    return "\n".join(lignes) + "\n"


# affiche un événement pendant que la mission tourne
def afficher_evenement(event: AgentEvent) -> None:
    line = formater_evenement(event)
    if line:
        typer.echo(line)


# résumé à la fin de la commande ask
def afficher_resume_agent(result: AgentRunResult) -> None:
    typer.echo("")
    if result.final_answer:
        typer.secho("Réponse finale :", bold=True)
        typer.echo(result.final_answer)
    if result.error:
        typer.secho(f"Erreur : {result.error}", fg=typer.colors.RED)
    cost = formater_cout(result.cost_usd, 5, "inconnu")
    color = typer.colors.RED
    if result.status == "COMPLETED":
        color = typer.colors.GREEN
    typer.secho(
        f"\n{result.status} ({result.stop_reason}) — {result.iterations} itérations, "
        f"{result.tool_calls} appels d'outils, {result.usage.total_tokens} tokens, coût ≈ {cost}",
        fg=color,
    )


# résumé à la fin d'une mission
def afficher_resume_mission(result: MissionResult) -> None:
    typer.echo("")
    if result.final_answer:
        typer.secho("=" * 60 + "\nRÉPONSE FINALE\n" + "=" * 60, bold=True)
        typer.echo(result.final_answer)
    if result.error:
        typer.secho(f"Erreur : {result.error}", fg=typer.colors.RED)
    if result.sources:
        typer.secho("\nSources :", bold=True)
        # on ne montre pas les sources jamais ouvertes
        for source in result.sources:
            if source.fetch_status == "PENDING":
                continue
            if source.fetch_status == "OK":
                status = "lue"
            else:
                status = f"{source.fetch_status} ({source.error})"
            typer.echo(f"  [{source.id}] {source.title or source.domain} — {source.url} — {status}")
        unread = compter_sources(result.sources, ["PENDING"])
        typer.echo(f"  ({unread} autres résultats de recherche non lus)")
    if result.plan:
        done = result.plan.compter(StepStatus.DONE)
        typer.echo(f"\nÉtapes réalisées : {done}/{len(result.plan.tasks)} | "
                   f"recherches : {result.searches_used} | preuves vérifiées : {len(result.evidence)}")
    cost = formater_cout(result.cost_usd, 5, "inconnu")
    typer.secho(
        f"{result.status} — {result.iterations} itérations, {result.tool_calls} appels d'outils, "
        f"{result.usage.total_tokens} tokens, coût ≈ {cost}",
        fg=STATUS_COLORS.get(result.status),
    )
    if result.report_path:
        typer.secho(f"Rapport : {result.report_path}", bold=True)
    if result.mission_id:
        typer.echo(f"Mission {id_court(result.mission_id)} — détails : research-agent show "
                   f"{id_court(result.mission_id)}")


# tableau de l'historique des missions
def afficher_historique(missions: list[MissionSummary]) -> None:
    if not missions:
        typer.echo("Aucune mission enregistrée.")
        return
    typer.secho(f"{'ID':<9} {'DATE':<17} {'STATUT':<10} {'ÉTAPES':<7} {'COÛT':<9} OBJECTIF", bold=True)
    for m in missions:
        steps = "-"
        if m.steps_total:
            steps = f"{m.steps_done}/{m.steps_total}"
        cost = formater_cout(m.cost_usd, 4, "-")
        objective = m.objective
        if len(objective) > 60:
            objective = objective[:57] + "..."
        typer.secho(f"{id_court(m.id):<9} {m.created_at:%Y-%m-%d %H:%M}  {m.status:<10} {steps:<7} "
                    f"{cost:<9} {objective}", fg=STATUS_COLORS.get(m.status))


# affiche l'état et la consommation d'une mission
def afficher_statut(saved: SavedMission) -> None:
    state = saved.state
    typer.secho(f"Mission {id_court(state.mission_id)} — {state.status}", bold=True,
                fg=STATUS_COLORS.get(state.status))
    typer.echo(f"Objectif : {state.mission}")
    typer.echo(f"Créée : {saved.created_at:%Y-%m-%d %H:%M} | mise à jour : {saved.updated_at:%Y-%m-%d %H:%M}")

    if state.plan:
        total = len(state.plan.tasks)
        done = state.plan.compter(StepStatus.DONE)
        # petite barre de progression avec des carrés
        bar = "#" * done + "-" * (total - done)
        typer.echo(f"Progression : {bar} {done}/{total} étapes")
        current = premiere_tache_non_terminee(state.plan)
        if current is not None:
            typer.echo(f"Prochaine étape : {current.id} — {current.description}")
    else:
        typer.echo("Plan : pas encore créé")

    limits = state.limits
    cost = formater_cout(state.cost_usd, 4, "?")
    typer.echo(
        f"Consommation : {state.iterations}/{limits.max_iterations} itérations, "
        f"{state.budget.searches_used}/{limits.max_searches} recherches, "
        f"{milliers(state.usage.total_tokens)}/{milliers(limits.max_total_tokens)} tokens, "
        f"{cost}/{limits.max_cost_usd}$, {state.elapsed_before:.0f}s/{limits.timeout_seconds:.0f}s"
    )
    read = compter_sources(saved.sources, ["OK"])
    failed = compter_sources(saved.sources, ["FAILED", "BLOCKED"])
    typer.echo(f"Sources : {len(saved.sources)} trouvées, {read} lues, {failed} en échec | "
               f"preuves vérifiées : {len(saved.evidence)}")
    if saved.missing_artifacts:
        typer.secho(f"Attention : texte de page manquant ou modifié : {', '.join(saved.missing_artifacts)}",
                    fg=typer.colors.YELLOW)
    if state.error:
        typer.secho(f"Erreur : {state.error}", fg=typer.colors.RED)
    if saved.report_path:
        typer.echo(f"Rapport : {saved.report_path}")
    # si la mission n'est pas finie on dit comment la reprendre
    if state.status in ("PAUSED", "RUNNING", "PLANNING", "PENDING"):
        typer.echo(f"→ Reprendre : research-agent resume {id_court(state.mission_id)}")


# première étape pas encore finie
def premiere_tache_non_terminee(plan):
    for task in plan.tasks:
        if task.status == StepStatus.RUNNING or task.status == StepStatus.PENDING:
            return task
    return None


def afficher_details(saved: SavedMission, events: list) -> None:
    afficher_statut(saved)
    state = saved.state
    if state.plan:
        typer.secho("\nPlan et résultats :", bold=True)
        for task in state.plan.tasks:
            ajout = ""
            if task.added_by_evaluation:
                ajout = " (ajoutée par l'évaluation)"
            typer.echo(f"  {STEP_SYMBOLS.get(task.status, '?')} {task.id} [{task.status}] "
                       f"{task.description}{ajout}")
            if task.result:
                summary = " ".join(task.result.split())
                typer.echo(f"      → {raccourcir(summary, 300)}")
            if task.error:
                typer.secho(f"      échec : {task.error}", fg=typer.colors.RED)

    if saved.evidence:
        typer.secho("\nPreuves vérifiées :", bold=True)
        for evidence in saved.evidence:
            typer.echo(f"  {evidence.id} [{evidence.source_id}] ({evidence.task_id}) {evidence.claim}")
            typer.echo(f"      « {raccourcir(evidence.quote, 200)} »")

    # on garde seulement les sources qu'on a essayé de lire
    consulted = []
    for source in saved.sources:
        if source.fetch_status != "PENDING":
            consulted.append(source)
    if consulted:
        typer.secho("\nSources consultées :", bold=True)
        for source in consulted:
            if source.fetch_status == "OK":
                status = "lue"
            else:
                status = f"{source.fetch_status} : {source.error}"
            typer.echo(f"  [{source.id}] {source.title or source.domain} — {source.url} ({status})")

    if state.evaluation_gaps:
        typer.secho("\nLacunes repérées par l'évaluation :", bold=True)
        for lacune in state.evaluation_gaps:
            typer.echo(f"  - {lacune}")

    if state.final_answer:
        typer.secho("\nRéponse finale :", bold=True)
        typer.echo(state.final_answer)

    if events:
        typer.secho(f"\nDerniers événements ({len(events)}) :", bold=True)
        for event in events:
            step = ""
            if event.event_type.startswith("task_"):
                step = f" [{event.payload.get('task_id', '')}]"
            typer.echo(f"  {event.created_at:%H:%M:%S} {event.event_type}{step}")
