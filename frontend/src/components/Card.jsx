import { useRef } from "react";
import { motion } from "framer-motion";

/** Glass card. The soft orange spotlight follows the mouse. */
export default function Card({ children, className = "", hoverable = false, instrument = false, onClick, as: Tag = "div", ...rest }) {
  const ref = useRef(null);
  const move = (event) => {
    const el = ref.current;
    if (!el) return;
    const box = el.getBoundingClientRect();
    el.style.setProperty("--mx", `${event.clientX - box.left}px`);
    el.style.setProperty("--my", `${event.clientY - box.top}px`);
  };
  const Component = motion[Tag] || motion.div;
  return (
    <Component
      ref={ref}
      onMouseMove={move}
      onClick={onClick}
      className={`card ${hoverable ? "hoverable" : ""} ${instrument ? "instrument" : ""} ${className}`}
      {...rest}
    >
      {children}
    </Component>
  );
}
