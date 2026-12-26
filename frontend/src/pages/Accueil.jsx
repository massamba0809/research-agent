import { useEffect, useState } from "react";
import { lancerMission, listerMissions } from "../api.js";
import { formaterDate } from "../outils.js";
import Statut from "../Statut.jsx";

export default function Accueil({ ouvrirMission }) {
  const [texte, setTexte] = useState("");
  const [missions, setMissions] = useState([]);
  const [erreur, setErreur] = useState("");
  const [envoiEnCours, setEnvoiEnCours] = useState(false);

  useEffect(() => {
    chargerMissions();
  }, []);

  async function chargerMissions() {
    try {
      const liste = await listerMissions();
      setMissions(liste);
    } catch (e) {
      setErreur(e.message);
    }
  }

  async function demarrer(evenement) {
    evenement.preventDefault();
    if (texte.trim().length < 3) {
      return;
    }
    setErreur("");
    setEnvoiEnCours(true);
    try {
      const reponse = await lancerMission(texte.trim());
      ouvrirMission(reponse.id);
    } catch (e) {
      setErreur(e.message);
    }
    setEnvoiEnCours(false);
  }

  let boutonTexte = "Lancer la recherche";
  if (envoiEnCours) {
    boutonTexte = "Démarrage...";
  }

  return (
    <div>
      <form className="carte nouvelle-mission" onSubmit={demarrer}>
        <h2>Nouvelle mission</h2>
        <textarea
          value={texte}
          onChange={(e) => setTexte(e.target.value)}
          placeholder="Ex. : Compare RAG et GraphRAG : principes, avantages et limites"
          rows={3}
        />
        <button type="submit" disabled={envoiEnCours || texte.trim().length < 3}>
          {boutonTexte}
        </button>
      </form>

      {erreur && <p className="erreur">{erreur}</p>}

      <div className="carte">
        <h2>Historique</h2>
        {missions.length === 0 && <p className="vide">Aucune mission pour l'instant.</p>}
        {missions.length > 0 && (
          <table className="liste">
            <thead>
              <tr>
                <th>Mission</th>
                <th>Statut</th>
                <th>Étapes</th>
                <th>Date</th>
              </tr>
            </thead>
            <tbody>
              {missions.map((mission) => (
                <tr key={mission.id} onClick={() => ouvrirMission(mission.id)}>
                  <td>{mission.objectif}</td>
                  <td><Statut valeur={mission.statut} /></td>
                  <td>{mission.etapes_terminees}/{mission.etapes_total}</td>
                  <td>{formaterDate(mission.cree_le)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
