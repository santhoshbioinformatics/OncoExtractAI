# Host the company workspace

The redesigned product runs as one ASGI process. It serves the browser interface and API from the same origin, so it can run behind an HTTPS reverse proxy or on a Docker host that supports a long-running container. Hosting must run Python, model inference, and local OCR. Use the research reviewer on a separate private instance.

## Run on your computer

Install Tesseract and set `ONCOEXTRACT_PRODUCT_MODEL_MANIFEST` in your local `.env` as described in the [product setup](PRODUCT.md). Then run from the checkout root:

```sh
make setup
make run-product
```

Open `http://127.0.0.1:8500`. If using another port, set the matching origin on the same command. The app compares the browser's origin with this setting before accepting requests that write state.

```sh
ONCOEXTRACT_PRODUCT_APP_URL=http://127.0.0.1:8510 make run-product PRODUCT_PORT=8510
```

`make run-app` starts the separate Streamlit dataset reviewer. `make run-product-streamlit` starts the previous company interface for compatibility.

## Build the portable image

```sh
docker build --file Dockerfile.product --tag oncoextract-product .
```

The image carries Python dependencies, OCR, app source, and the bundled synthetic examples. It reads model artifacts from a private mount at runtime. Put an operator-approved manifest at the mount root as `product-models.json`. Use the existing [manifest example](../configs/product-models.example.json), replacing each artifact path with its absolute path **inside** the container, such as `/artifacts/ml/model.joblib`, and its real SHA-256. The optional evaluation path may point to an aggregate metrics file on the same mount. Keep artifact bytes and settings out of Git and grant the container user read access. The default user and group are both `10001` and can be set at build time with `APP_UID` and `APP_GID`.

The container listens on `0.0.0.0:$PORT` (`7860` by default). Configure an HTTPS health check at `/health`, set `ONCOEXTRACT_PRODUCT_APP_URL` to the public origin without a path, and use a single instance and worker. The app marks cookies secure for HTTPS origins. Model availability is shown in the workspace, while `/health` reports whether the server can respond.

## Use a free hostname with Docker and Caddy

Use an existing Docker host with a public IP or an eligible free VM. Oracle's Always Free Ampere instances are one option when capacity is available in your home region. Idle instances can be reclaimed, so keep backups and verify your account's allowances when provisioning. [Oracle Always Free compute](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm)

1. Register a free `duckdns.org` subdomain and point it to your host's public IP address. Open TCP 80 and 443 to the host through both your provider firewall and the operating system firewall. [Duck DNS](https://www.duckdns.org/why.jsp)
2. Build the product image on that host. Put the trusted files in a private host directory, change the two example shell values below, and start the container:

   ```sh
   PRODUCT_HOST=oncoextract-demo.duckdns.org
   PRODUCT_ARTIFACT_DIR=/srv/oncoextract/artifacts
   docker volume create oncoextract-product-state
   docker run --detach --restart unless-stopped --name oncoextract-product \
     --publish 127.0.0.1:8500:7860 \
     --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev \
     --cap-drop ALL --security-opt no-new-privileges \
     --mount type=volume,source=oncoextract-product-state,target=/work \
     --mount "type=bind,source=$PRODUCT_ARTIFACT_DIR,target=/artifacts,readonly" \
     --env "ONCOEXTRACT_PRODUCT_APP_URL=https://$PRODUCT_HOST" \
     --env ONCOEXTRACT_PRODUCT_UPLOAD_POLICY=demo \
     oncoextract-product
   ```

3. Install Caddy on the host and configure the reverse proxy. Substitute the same hostname and reload Caddy. Caddy provisions and renews HTTPS certificates when DNS and ports are reachable. [Caddy automatic HTTPS](https://caddyserver.com/docs/automatic-https)

   ```caddyfile
   oncoextract-demo.duckdns.org {
       reverse_proxy 127.0.0.1:8500
   }
   ```

4. Visit the HTTPS address directly and check the synthetic report workflow, model selection, and export. The `demo` upload policy only accepts bundled synthetic examples. For an approved private deployment, set `ONCOEXTRACT_PRODUCT_UPLOAD_POLICY=approved` to enable document uploads and pasted text.

For a temporary link without registering a domain, start a [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) with `cloudflared tunnel --url http://127.0.0.1:8500`. Use its assigned HTTPS origin in a separate demo container bound on that port, with no Stripe credentials and an isolated account database. The URL works while the tunnel process is active.

## Use a Vercel address

Deploy the browser interface on Vercel and run the Docker container on an HTTPS host. Vercel forwards `/api/*` and `/health` to that host, so sign-in and document review use the Vercel address in the browser. Keep model files and account storage on the Docker host. Vercel Hobby covers personal, noncommercial projects. Use a commercial Vercel plan for company use. [External rewrites](https://vercel.com/docs/routing/rewrites) · [Plan terms](https://vercel.com/docs/limits/fair-use-guidelines#commercial-usage)

1. Choose the Vercel project's public address in its Domains settings. Start the Docker container with `ONCOEXTRACT_PRODUCT_APP_URL` equal to that exact HTTPS origin, for example `https://oncoextract-demo.vercel.app`. Use the `demo` upload policy, an isolated account volume, and no Stripe credentials for a public demonstration. Give the Docker backend a separate HTTPS address that Vercel can reach.
2. From this checkout, generate and deploy the public frontend. Replace the placeholder origin and project name with your actual values.

   ```sh
   workspace_stage="$(mktemp -d)"
   python3 deploy/vercel/prepare.py \
     --backend-origin https://api.example.com \
     --output-dir "$workspace_stage"
   vercel link --cwd "$workspace_stage" --project oncoextract-demo
   vercel deploy --cwd "$workspace_stage" --prod
   ```

   The stage contains the static interface and its routing configuration only. Deploy from the staged directory to exclude local patient files, model artifacts, and application credentials. [Vercel CLI deploy](https://vercel.com/docs/cli/deploy)
3. From the chosen Vercel address, check `/health`, then create a test account and run the bundled sample. Confirm sign-out and a fresh sign-in work. The backend enforces the configured hostname on browser writes, so use the same address for the smoke test and for later sign-in.

## Accounts, Stripe, and report data

Mount persistent writable storage at `/work` for the SQLite account and subscription ledger. Back up the account database through SQLite's backup mechanism or while the service is stopped. Ephemeral filesystem hosts can run synthetic previews, but lose accounts, usage, and Stripe customer mappings at restart. They also need a supported way to provision the private models again at startup.

Set Stripe sandbox values through the host's secret manager or a private environment file passed with `docker run --env-file`. Point your Stripe test webhook to `https://your-product-host/api/stripe/webhook`, using that endpoint's signing secret. For localhost use `stripe listen --forward-to http://127.0.0.1:8500/api/stripe/webhook` and the listener's secret. The ASGI service handles the webhook directly. Configure monthly test Price IDs and the customer portal as described in the [product setup](PRODUCT.md).

The hosted demo uses self-registered company-owner accounts. Drafts live in memory during a signed-in session and are lost when the process restarts. Before bringing real reports or customers onto a deployment, validate extraction performance for its use, restrict access to approved users, and establish privacy controls, operational monitoring, and support. See the [model and data card](MODEL_DATA_CARD.md).
