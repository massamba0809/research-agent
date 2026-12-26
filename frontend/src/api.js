// envoie une requête au serveur et renvoie la réponse en json
async function appeler(url, options) {
  const reponse = await fetch(url, options);
  const donnees = await reponse.json();
  if (!reponse.ok) {
    let message = "Erreur du serveur";
    if (typeof donnees.detail === "string") {
      message = donnees.detail;
    }
    throw new Error(message);
  }
  return donnees;
}

function envoyer(url, corps) {
  return appeler(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(corps),
  });
}

export function listerMissions() {
  return appeler("/api/missions");
}

export function lancerMission(texte) {
  return envoyer("/api/missions", { mission: texte });
}

export function lireMission(id) {
  return appeler(`/api/missions/${id}`);
}

export function lireEvenements(id) {
  return appeler(`/api/missions/${id}/evenements`);
}

export function lireRapport(id) {
  return appeler(`/api/missions/${id}/rapport`);
}

export function arreterMission(id) {
  return envoyer(`/api/missions/${id}/arreter`, {});
}

export function reprendreMission(id) {
  return envoyer(`/api/missions/${id}/reprendre`, {});
}
