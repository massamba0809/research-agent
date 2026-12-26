export function formaterDate(texte) {
  if (!texte) {
    return "-";
  }
  const date = new Date(texte);
  return date.toLocaleString("fr-FR", { dateStyle: "short", timeStyle: "short" });
}

// une mission en pause ou en échec peut être reprise
export function peutReprendre(mission) {
  if (mission.en_cours) {
    return false;
  }
  return mission.statut === "PAUSED" || mission.statut === "RUNNING" || mission.statut === "PLANNING"
    || mission.statut === "EVALUATING";
}
