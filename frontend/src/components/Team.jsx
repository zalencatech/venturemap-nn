import { TEAM } from "../config.js";
import Reveal from "./Reveal.jsx";

export default function Team() {
  return (
    <section id="team" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">09 · The group</p>
          <h2>Team</h2>
        </Reveal>
        <div className="grid-4">
          {TEAM.map((member, i) => (
            <Reveal key={member.roll} delay={i * 80}>
              <div className="panel member">
                <div className="monogram" aria-hidden="true">{member.name.split(" ").filter((w) => /[A-Za-z]/.test(w[0])).slice(0, 2).map((w) => w[0]).join("")}</div>
                <h3>{member.name}</h3>
                <p>{member.roll}</p>
              </div>
            </Reveal>
          ))}
        </div>
      </div>
    </section>
  );
}
