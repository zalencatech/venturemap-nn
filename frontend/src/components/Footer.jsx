import { GITHUB_REPO_URL } from "../config.js";

export default function Footer() {
  return (
    <footer className="site-footer">
      <div className="container footer-inner">
        <div>
          <strong>VentureMap Neural</strong> — Programming for AI, Project 3. Data: World Bank World Development Indicators.
          <br />For education only.
        </div>
        <a href={GITHUB_REPO_URL} target="_blank" rel="noreferrer">View source on GitHub ↗</a>
      </div>
    </footer>
  );
}
