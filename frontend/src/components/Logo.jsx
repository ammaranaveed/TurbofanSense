export default function Logo({ size = 30 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <rect width="64" height="64" rx="18" fill="var(--ink)" />
      <g transform="translate(32 32)" fill="var(--accent)">
        <path id="logo-blade" d="M-3-6C-4-14-3-20 0-25 3-20 4-14 3-6Z" />
        {[60, 120, 180, 240, 300].map((a) => <use key={a} href="#logo-blade" transform={`rotate(${a})`} />)}
      </g>
      <circle cx="32" cy="32" r="6" fill="var(--bg)" />
    </svg>
  );
}
