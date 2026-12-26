const NOMS = {
  PENDING: "en attente",
  PLANNING: "planification",
  RUNNING: "en cours",
  EVALUATING: "évaluation",
  COMPLETED: "terminée",
  FAILED: "échec",
  CANCELLED: "annulée",
  PAUSED: "en pause",
  DONE: "faite",
  SKIPPED: "sautée",
};

export default function Statut({ valeur }) {
  let nom = NOMS[valeur];
  if (!nom) {
    nom = valeur;
  }
  return <span className={"statut statut-" + valeur.toLowerCase()}>{nom}</span>;
}
