import { useEffect, useRef } from "react";
import { useReducedMotion } from "framer-motion";

const BLADES = 18;
/** A turbofan front view. The fan spins up when the pointer is over it. */
export default function TurbofanArt() {
  const bladesRef = useRef(null);
  const target = useRef(0.35);
  const reduce = useReducedMotion();

  useEffect(() => {
    if (reduce) return undefined;
    let frame, last = performance.now(), angle = 0, speed = 0.35;
    const tick = (now) => {
      const dt = Math.min(now - last, 50); last = now;
      speed += (target.current - speed) * 0.05; // smooth spin-up and spin-down
      angle = (angle + speed * dt * 0.06) % 360;
      bladesRef.current?.setAttribute("transform", `rotate(${angle} 200 200)`);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [reduce]);

  return (
    <div className="fan-wrap" onPointerEnter={() => { target.current = 4.5; }} onPointerLeave={() => { target.current = 0.35; }}>
      <svg viewBox="0 0 400 400" className="fan-art" role="img" aria-label="Animated turbofan engine">
        <defs>
          <radialGradient id="fan-glow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="var(--accent)" stopOpacity="0.5" />
            <stop offset="70%" stopColor="var(--accent)" stopOpacity="0.06" />
            <stop offset="100%" stopColor="var(--accent)" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="blade" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="var(--ink)" />
            <stop offset="100%" stopColor="var(--ink-2)" />
          </linearGradient>
          <radialGradient id="hub" cx="40%" cy="35%" r="70%">
            <stop offset="0%" stopColor="var(--accent-2)" />
            <stop offset="100%" stopColor="var(--accent)" />
          </radialGradient>
        </defs>
        <circle cx="200" cy="200" r="198" fill="url(#fan-glow)" />
        <circle cx="200" cy="200" r="178" fill="none" stroke="var(--line-strong)" strokeWidth="1.2" strokeDasharray="2 7" className="ring-spin" />
        <circle cx="200" cy="200" r="160" fill="var(--instrument)" stroke="var(--ink)" strokeWidth="6" />
        <circle cx="200" cy="200" r="152" fill="none" stroke="rgba(255,255,255,0.12)" strokeWidth="1.5" />
        <g ref={bladesRef}>
          {Array.from({ length: BLADES }, (_, i) => (
            <path key={i} d="M196 170C189 132 192 92 206 48C219 92 219 132 207 170Z" fill="url(#blade)" stroke="rgba(255,255,255,0.28)"
              strokeWidth="0.8" transform={`rotate(${(360 / BLADES) * i} 200 200)`} opacity="0.96" />
          ))}
        </g>
        <circle cx="200" cy="200" r="40" fill="var(--instrument-2)" stroke="rgba(255,255,255,0.2)" strokeWidth="2" />
        <circle cx="200" cy="200" r="30" fill="url(#hub)" />
        <circle cx="200" cy="200" r="9" fill="var(--instrument)" />
      </svg>
      <div className="fan-chip c1"><i style={{ background: "var(--good)" }} /> 21 sensors per cycle</div>
      <div className="fan-chip c2"><i style={{ background: "var(--accent)" }} /> LSTM · window 50</div>
      <div className="fan-chip c3"><i style={{ background: "var(--teal)" }} /> tracked in MLflow</div>
    </div>
  );
}
