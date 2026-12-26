import { useState } from "react";
import Accueil from "./pages/Accueil.jsx";
import Mission from "./pages/Mission.jsx";

export default function App() {
  const [missionChoisie, setMissionChoisie] = useState(null);

  function revenirAccueil() {
    setMissionChoisie(null);
  }

  let page = <Accueil ouvrirMission={setMissionChoisie} />;
  if (missionChoisie !== null) {
    page = <Mission id={missionChoisie} retour={revenirAccueil} />;
  }

  return (
    <div className="app">
      <header className="entete">
        <button className="titre" onClick={revenirAccueil}>Research Agent</button>
        <span className="sous-titre">DeepSeek + Tavily</span>
      </header>
      <main>{page}</main>
    </div>
  );
}
