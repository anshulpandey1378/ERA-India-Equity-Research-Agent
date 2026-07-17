# ERA India portfolio deployment

The deployable application is a Docker-based FastAPI service. It listens on the hosting platform's `PORT` environment variable and defaults to port `7860` locally.

## Portfolio safeguards

- `ERA_DEMO_MODE=true` removes the public login wall and uses a non-privileged portfolio visitor identity.
- Each browser/network signature receives one live report trial per service day.
- `ERA_DEMO_MAX_CONCURRENT` limits simultaneous report generation.
- `ERA_DEMO_DAILY_LIMIT` caps total live generations for the service day.
- The bundled Reliance sample remains available if live capacity or an external provider is unavailable.
- Local API configuration files are excluded from the container. Hosted secrets are read from environment variables.

## Required protected secrets

Configure provider values in the hosting platform's protected Secrets panel. Never commit `config.ini`, `.env`, `OAI_CONFIG_LIST`, or `config_api_keys`.

- `FMP_API_KEY`
- `OPENAI_API_KEY`
- `OPENAI_BASE_URL` when using a compatible proxy provider
- `OPENAI_MODEL_NAME` when overriding the configured model

Optional provider variables are documented in `deployment.env.example`.

## Render Blueprint

1. Connect the private GitHub repository to Render.
2. Create a Blueprint from the root `render.yaml` file.
3. Enter the protected provider variables when Render prompts for them.
4. Confirm the Free web-service plan and Singapore region.
5. Wait for the Docker build and `/` health check to complete.
6. Use the generated `https://<service-name>.onrender.com` URL on the CV.

The free filesystem is temporary. Generated visitor reports can disappear after a restart, while the bundled sample is restored from the container image.
