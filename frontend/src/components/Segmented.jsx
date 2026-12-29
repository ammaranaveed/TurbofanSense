import { motion } from "framer-motion";
import { useId } from "react";

export default function Segmented({ options, value, onChange, className = "" }) {
  const group = useId();
  return (
    <div className={`seg ${className}`} role="tablist">
      {options.map((option) => {
        const on = option.value === value;
        return (
          <button key={option.value} role="tab" aria-selected={on} className={on ? "on" : ""} onClick={() => onChange(option.value)}>
            {on && <motion.span layoutId={`seg-${group}`} className="seg-pill" transition={{ type: "spring", stiffness: 420, damping: 36 }} />}
            {option.label}
            {option.sub && <small>{option.sub}</small>}
          </button>
        );
      })}
    </div>
  );
}
