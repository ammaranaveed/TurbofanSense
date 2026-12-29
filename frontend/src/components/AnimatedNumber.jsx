import { useEffect, useRef, useState } from "react";
import { animate, useReducedMotion } from "framer-motion";

export default function AnimatedNumber({ value, decimals = 0, duration = 1.2, prefix = "", suffix = "" }) {
  const [display, setDisplay] = useState(0);
  const previous = useRef(0);
  const reduce = useReducedMotion();
  useEffect(() => {
    if (value === null || value === undefined || Number.isNaN(value)) return undefined;
    if (reduce) { setDisplay(value); previous.current = value; return undefined; }
    const controls = animate(previous.current, value, { duration, ease: [0.22, 1, 0.36, 1], onUpdate: setDisplay });
    previous.current = value;
    return () => controls.stop();
  }, [value, duration, reduce]);
  const text = Number(display).toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
  return <>{prefix}{text}{suffix}</>;
}
