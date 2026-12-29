# TurbofanSense web app

React + Vite dashboard for the TurbofanSense API. Pages: Home, Cockpit, Fleet, Your data, Model lab, How it works.

```powershell
copy .env.example .env     # VITE_API_URL=http://127.0.0.1:8000
npm install
npm run dev                # http://localhost:5173  (start the API first)
npm run build              # production build in dist/
```

Stack: React 19, React Router, Framer Motion, Recharts, Lucide icons, self-hosted fonts (Fontsource).
All styling is plain CSS with design tokens in `src/index.css`; light and "night flight" themes.
