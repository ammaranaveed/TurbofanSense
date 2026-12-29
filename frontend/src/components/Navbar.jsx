import { NavLink, useLocation, Link } from "react-router-dom";
import { motion } from "framer-motion";
import { Gauge, Home, Radar, Upload, FlaskConical, Workflow, Sun, Moon } from "lucide-react";
import { useEffect, useState } from "react";
import Logo from "./Logo";
import GithubIcon from "./GithubIcon";
import { REPO_URL } from "../lib/constants";

const LINKS = [
  { to: "/", label: "Home", icon: Home, end: true },
  { to: "/monitor", label: "Cockpit", icon: Gauge },
  { to: "/fleet", label: "Fleet", icon: Radar },
  { to: "/studio", label: "Your data", icon: Upload },
  { to: "/lab", label: "Model lab", icon: FlaskConical },
  { to: "/pipeline", label: "How it works", icon: Workflow },
];

function ThemeToggle() {
  const [theme, setTheme] = useState(() => document.documentElement.getAttribute("data-theme") || "light");
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("tfs-theme", theme); } catch { /* private mode */ }
  }, [theme]);
  return (
    <button className="icon-btn" aria-label={`Switch to ${theme === "light" ? "night" : "light"} mode`}
      title={theme === "light" ? "Night flight mode" : "Daylight mode"} onClick={() => setTheme(theme === "light" ? "dark" : "light")}>
      {theme === "light" ? <Moon size={19} /> : <Sun size={19} />}
    </button>
  );
}

export default function Navbar() {
  const { pathname } = useLocation();
  const isActive = (link) => (link.end ? pathname === link.to : pathname.startsWith(link.to));
  return (
    <header className="nav">
      <nav className="nav-inner" aria-label="Main">
        <Link to="/" className="brand" aria-label="TurbofanSense home">
          <Logo /> <span>Turbofan<b>Sense</b></span>
        </Link>
        <div className="nav-links">
          {LINKS.map((link) => {
            const Icon = link.icon;
            const active = isActive(link);
            return (
              <NavLink key={link.to} to={link.to} end={link.end} className={`nav-link ${active ? "active" : ""}`} aria-label={link.label}>
                {active && <motion.span layoutId="nav-pill" className="nav-pill" transition={{ type: "spring", stiffness: 420, damping: 34 }} />}
                <Icon size={17} />
                <span>{link.label}</span>
              </NavLink>
            );
          })}
        </div>
        <div className="nav-tools">
          <ThemeToggle />
          <a className="icon-btn hide-sm" href={REPO_URL} target="_blank" rel="noreferrer" aria-label="GitHub repository" title="View the code on GitHub">
            <GithubIcon size={19} />
          </a>
        </div>
      </nav>
    </header>
  );
}
