# Deployment configuration for production-ml-pipeline

Nothing in this folder deploys automatically, and it uses no paid service by default.

## Local
```bash
docker compose up --build
```
The app listens on port 8000. Check `http://localhost:8000/health`.

## Secrets
Put real keys only in a local `.env` file, which is ignored by Git and Docker, or in the hosting platform's secret settings. Never commit keys. `.env.example` lists the variable names.

## Optional container hosting
`deploy/cloudrun.example.yaml` and `deploy/render.example.yaml` are templates for running the same image on a container host. They are not applied by CI. Applying either one needs Rohit's approval, and any paid plan must be avoided.
