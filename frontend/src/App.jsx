import { Suspense, lazy, useEffect } from "react";
import { Route, Routes, useLocation } from "react-router-dom";
import { motion } from "framer-motion";
import Background from "./components/Background";
import Navbar from "./components/Navbar";
import Footer from "./components/Footer";
import Home from "./pages/Home";
const Monitor = lazy(() => import("./pages/Monitor"));
const Fleet = lazy(() => import("./pages/Fleet"));
const Studio = lazy(() => import("./pages/Studio"));
const Lab = lazy(() => import("./pages/Lab"));
const Pipeline = lazy(() => import("./pages/Pipeline"));
import { prefetch } from "./lib/api";

function NotFound() {
  return (
    <div className="container" style={{ textAlign: "center", padding: "80px 0" }}>
      <h1 style={{ fontSize: 72 }}>404</h1>
      <p style={{ color: "var(--ink-2)", marginTop: 12 }}>This page flew off the radar.</p>
    </div>
  );
}

function Page({ children }) {
  const { pathname } = useLocation();
  useEffect(() => { window.scrollTo({ top: 0, behavior: "instant" }); }, [pathname]);
  return (
    <motion.main className="page" key={pathname} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.55, ease: [0.22, 1, 0.36, 1] }}>
      {children}
    </motion.main>
  );
}

export default function App() {
  // wake the model server up early, so the first real request is fast
  useEffect(() => { prefetch("/api/overview"); prefetch("/api/fleet/FD001"); }, []);
  return (
    <div className="shell">
      <Background />
      <Navbar />
      <Suspense fallback={<div className="container" style={{ padding: "160px 0", display: "grid", placeItems: "center" }}><div className="spinner" /></div>}>
      <Routes>
        <Route path="/" element={<Page><Home /></Page>} />
        <Route path="/monitor" element={<Page><Monitor /></Page>} />
        <Route path="/fleet" element={<Page><Fleet /></Page>} />
        <Route path="/studio" element={<Page><Studio /></Page>} />
        <Route path="/lab" element={<Page><Lab /></Page>} />
        <Route path="/pipeline" element={<Page><Pipeline /></Page>} />
        <Route path="*" element={<Page><NotFound /></Page>} />
      </Routes>
      </Suspense>
      <Footer />
    </div>
  );
}
