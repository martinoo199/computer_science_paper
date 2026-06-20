# ⚛️ Fusion Hub

A static **link directory & information site about nuclear fusion** — curated
resources, major research projects, organizations, private fusion companies,
a milestone timeline, and a glossary. Built as a fast, dependency-free static
site, ready to deploy on **Vercel**.

## Files

| File | Purpose |
|------|---------|
| `index.html` | All page content & structure |
| `styles.css` | Styling (dark, responsive theme) |
| `script.js` | Footer year + scroll reveal animations |
| `vercel.json` | Static deployment config (clean URLs) |

## Run it locally

No build step or dependencies are required — it's plain HTML/CSS/JS.

```bash
cd nuclear-fusion-site
python3 -m http.server 3000
```

Then open <http://localhost:3000>.

## Deploy to Vercel

### Option A — Dashboard (recommended)
1. Push this repo to GitHub (already done on this branch).
2. Go to <https://vercel.com/new> and import the repository.
3. Set **Root Directory** to `nuclear-fusion-site`.
4. Framework preset: **Other** (no build command, no output dir needed).
5. Click **Deploy** — you'll get a `*.vercel.app` link.

### Option B — Vercel CLI
```bash
npm i -g vercel
cd nuclear-fusion-site
vercel        # preview deployment
vercel --prod # production deployment (gives the public link)
```

## License / disclaimer
Educational project. Not affiliated with any of the linked organizations.
All external links point to their respective owners.
