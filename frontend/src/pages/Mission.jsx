import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { arreterMission, lireEvenements, lireMission, lireRapport, reprendreMission } from "../api.js";
import { peutReprendre } from "../outils.js";
import Statut from "../Statut.jsx";

const DELAI_RAFRAICHISSEMENT = 2000;

export default function Mission({ id, retour }) {
  const [mission, setMission] = useState(null);
  const [evenements, setEvenements] = useState([]);
  const [rapport, setRapport] = useState("");
  const [onglet, setOnglet] = useState("journal");
  const [erreur, setErreur] = useState("");
  const [compteur, setCompteur] = useState(0);
  const finJournal = useRef(null);

  // on recharge la mission, et toutes les 2 secondes tant qu'elle tourne
  useEffect(() => {
    let annule = false;
    let minuteur = null;

    async function charger() {
      try {
        const donnees = await lireMission(id);
        const journal = await lireEvenements(id);
        if (annule) {
          return;
        }
        setMission(donnees);
        setEvenements(journal.evenements);
        if (journal.en_cours) {
          minuteur = setTimeout(charger, DELAI_RAFRAICHISSEMENT);
        } else {
          chargerRapport();
        }
      } catch (e) {
        if (!annule) {
          setErreur(e.message);
        }
      }
    }

    async function chargerRapport() {
      try {
        const donnees = await lireRapport(id);
        if (!annule) {
          setRapport(donnees.markdown);
        }
      } catch (e) {
        setRapport("");
      }
    }

    charger();
    return () => {
      annule = true;
      clearTimeout(minuteur);
    };
  }, [id, compteur]);

  // on descend en bas du journal quand il grandit
  useEffect(() => {
    if (finJournal.current) {
      finJournal.current.scrollIntoView({ block: "nearest" });
    }
  }, [evenements.length]);

  // une mission terminée s'ouvre sur son rapport
  useEffect(() => {
    if (rapport && mission && !mission.en_cours) {
      setOnglet("rapport");
    }
  }, [rapport]);

  async function arreter() {
    setErreur("");
    try {
      await arreterMission(id);
      setCompteur(compteur + 1);
    } catch (e) {
      setErreur(e.message);
    }
  }

  async function reprendre() {
    setErreur("");
    try {
      await reprendreMission(id);
      setOnglet("journal");
      setCompteur(compteur + 1);
    } catch (e) {
      setErreur(e.message);
    }
  }

  function classeOnglet(nom) {
    if (onglet === nom) {
      return "actif";
    }
    return "";
  }

  if (mission === null) {
    return (
      <div>
        <button className="lien" onClick={retour}>Retour</button>
        {erreur && <p className="erreur">{erreur}</p>}
        {!erreur && <p className="vide">Chargement...</p>}
      </div>
    );
  }

  let taches = [];
  if (mission.plan) {
    taches = mission.plan.tasks;
  }

  return (
    <div>
      <button className="lien" onClick={retour}>Retour</button>

      <div className="carte">
        <div className="ligne-titre">
          <h2>{mission.objectif}</h2>
          <Statut valeur={mission.statut} />
        </div>
        <div className="boutons">
          {mission.en_cours && <button className="secondaire" onClick={arreter}>Mettre en pause</button>}
          {peutReprendre(mission) && <button onClick={reprendre}>Reprendre</button>}
        </div>
        {mission.erreur && <p className="erreur">{mission.erreur}</p>}
        {erreur && <p className="erreur">{erreur}</p>}
      </div>

      {taches.length > 0 && (
        <div className="carte">
          <h3>Plan</h3>
          <ol className="plan">
            {taches.map((tache) => (
              <li key={tache.id}>
                <Statut valeur={tache.status} />
                <span>{tache.description}</span>
              </li>
            ))}
          </ol>
        </div>
      )}

      <div className="onglets">
        <button className={classeOnglet("journal")} onClick={() => setOnglet("journal")}>
          Journal
        </button>
        <button className={classeOnglet("rapport")} onClick={() => setOnglet("rapport")}>
          Rapport
        </button>
        <button className={classeOnglet("sources")} onClick={() => setOnglet("sources")}>
          Sources ({mission.sources.length})
        </button>
      </div>

      <div className="carte">
        {onglet === "journal" && (
          <pre className="journal">
            {evenements.map((evenement, index) => (
              <div key={index}>{evenement.texte}</div>
            ))}
            {mission.en_cours && <div className="attente">en cours...</div>}
            <div ref={finJournal} />
          </pre>
        )}

        {onglet === "rapport" && !rapport && <p className="vide">Pas encore de rapport.</p>}
        {onglet === "rapport" && rapport && (
          <div className="rapport">
            <Markdown remarkPlugins={[remarkGfm]}>{rapport}</Markdown>
          </div>
        )}

        {onglet === "sources" && mission.sources.length === 0 && <p className="vide">Aucune source.</p>}
        {onglet === "sources" && mission.sources.length > 0 && (
          <ul className="sources">
            {mission.sources.map((source) => (
              <li key={source.id}>
                <span className="code">{source.id}</span>
                <a href={source.url} target="_blank" rel="noreferrer">{source.title || source.url}</a>
                <span className="domaine">{source.domain} - {source.fetch_status}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
