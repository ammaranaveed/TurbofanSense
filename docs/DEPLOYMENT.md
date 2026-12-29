# Deployment guide

The project has two deployable parts that live in the same repository:

| Part | Folder | What it is | Where it runs |
|---|---|---|---|
| API | `api/` | FastAPI + NumPy (no PyTorch), serves the exported models | Vercel (Python) or any container host |
| Web app | `frontend/` | React + Vite dashboard | Vercel (static) |

The API does not need PyTorch or MLflow. `scripts/export_bundle.py` exports the registered champion
models to `api/bundle/` (weights, preprocessing parameters, demo engines) and the API re-implements the
three networks in NumPy. Tests check that its output equals PyTorch's.

## 1. Export the bundle (once, on your laptop)

```powershell
pip install httpx                      # needed by the API tests
python scripts/export_bundle.py        # writes api/bundle/  (a few MB)
python -m pytest tests/test_api.py -q
git add api/bundle
git commit -m "feat: export model bundle for the API"
git push
```

## 2. Run everything locally

```powershell
# terminal 1: the API
cd api
pip install -r requirements.txt        # fastapi, uvicorn, numpy
uvicorn main:app --reload              # http://127.0.0.1:8000  (docs: /docs)

# terminal 2: the web app
cd frontend
copy .env.example .env                 # points the app at http://127.0.0.1:8000
npm install
npm run dev                            # http://localhost:5173
```

## 3. Deploy the API on Vercel (free Hobby plan)

1. Push the repository to GitHub (the `api/bundle` folder must be committed).
2. On vercel.com choose **Add New, Project**, import the repository.
3. Set **Root Directory** to `api`. Vercel detects FastAPI from `requirements.txt` and `main.py`.
4. Deploy. You get a URL such as `https://turbofansense-api.vercel.app`.
5. Check `https://<your-api>/api/health`. It should answer `{"status": "ok", ...}`.
   The interactive documentation is at `https://<your-api>/docs`.

Optional environment variable: `ALLOWED_ORIGINS` (comma separated). By default every origin is allowed,
which is fine for a public read-only demo API.

## 4. Deploy the web app on Vercel

1. **Add New, Project** again and import the same repository.
2. Set **Root Directory** to `frontend` (framework preset: Vite).
3. Add the environment variable **`VITE_API_URL`** with the API URL from step 3
   (no trailing slash), for example `https://turbofansense-api.vercel.app`.
4. Deploy. `vercel.json` makes all routes fall back to `index.html`.

If you change `VITE_API_URL` later, redeploy the web app (the value is baked in at build time).

## Alternative for the API: Hugging Face Spaces (Docker)

1. Create a new Space, SDK **Docker**.
2. Copy the contents of `api/` into the Space repository and rename `HF_SPACE_README.md` to `README.md`.
3. The Space builds the `Dockerfile` and serves the API on port 7860.
4. Use `https://<user>-<space>.hf.space` as `VITE_API_URL`.

## Notes

* Free servers go to sleep when idle. The first request after a pause can take a while, and the web app
  tells the visitor when that happens.
* The demo engines are taken from NASA's official **test** files, so the models never trained on them.
* The health bands (healthy, watch, warning, critical at 80, 40 and 15 cycles) are illustrative and not
  part of the NASA data set.
