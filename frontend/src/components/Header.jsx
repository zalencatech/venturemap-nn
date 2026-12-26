import { useEffect, useState } from "react";

const LINKS = [
  ["checklist", "Checklist"],
  ["network", "Network"],
  ["tuning", "Optuna"],
  ["training", "Training"],
  ["mlflow", "MLflow"],
  ["test", "Test results"],
  ["drivers", "Drivers"],
  ["countries", "Countries"],
  ["whatif", "What-if"],
  ["dataset", "Dataset"],
  ["team", "Team"],
];

export default function Header({ ready }) {
  const [active, setActive] = useState("");

  useEffect(() => {
    if (!ready) return;
    const observer = new IntersectionObserver(
      (entries) => entries.forEach((entry) => entry.isIntersecting && setActive(entry.target.id)),
      { rootMargin: "-45% 0px -50% 0px" }
    );
    LINKS.forEach(([id]) => {
      const node = document.getElementById(id);
      if (node) observer.observe(node);
    });
    return () => observer.disconnect();
  }, [ready]);

  return (
    <header className="site-header">
      <div className="container header-inner">
        <a href="#top" className="brand">
          <span className="brand-mark" aria-hidden="true">ML</span>
          <span className="brand-name">VentureMap Neural</span>
        </a>
        {ready && (
          <nav aria-label="Sections" className="nav">
            {LINKS.map(([id, label]) => (
              <a key={id} href={`#${id}`} className={active === id ? "active" : ""}>{label}</a>
            ))}
          </nav>
        )}
      </div>
    </header>
  );
}
