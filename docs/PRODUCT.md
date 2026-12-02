# Local company extraction product

The company workspace runs on localhost and supports account registration, model selection, document verification, extraction, human answer review, usage tracking, and Stripe test subscriptions. The existing reviewer and research demo remain available through their original commands.

## Configure and run

Use Python 3.13, Tesseract, and the locked project environment. Configure paths in the untracked `.env` file. The settings in `.env.example` describe each product and Stripe variable.

Set `ONCOEXTRACT_PRODUCT_MODEL_MANIFEST` to a private JSON file following `configs/product-models.example.json`. Each model entry identifies a trusted artifact and the SHA-256 of its exact bytes. Compute an artifact's digest with `shasum -a 256 /private/path/to/model.joblib`. The optional evaluation path points to aggregate metrics. The server verifies artifact bytes before deserialization.

```sh
make setup
make run-product
```

Open http://127.0.0.1:8500. Choose **Create a workspace** to register a company owner. This local version provides one owner account per company workspace. Passwords are hashed with scrypt. Sessions expire after eight hours by default.

Account, billing, and extraction-usage metadata lives in `ONCOEXTRACT_PRODUCT_DB_PATH`, under the private product state directory. Reports, PDF images, extracted text, evidence, and reviewed answers stay in server memory for the current Streamlit session. Company sign-out and clearing a report discard session document state. Keep downloaded exports private.

## Extract and review

1. Upload a PDF, text, Word document, or image, or paste approved report text. A bundled synthetic example is available for demonstration.
2. Verify the text. PDFs require every page to be accepted or explicitly excluded as blank. Editing a verified page requires verification again.
3. Select **Logistic regression**, **Linear SVM**, or **XGBoost**, then run extraction. Each successful model run uses one extraction credit. Failed inference releases its reserved credit. Quotas include in-flight runs and are enforced in the account service.
4. Inspect the four field values, documentation statuses, and exact evidence. The machine draft can be downloaded as JSON.
5. Open **Verify or correct the extracted answers**. Choose a decision for every field. Choose **Correct** to apply edited values, statuses, evidence, or alternatives. Complete the review to download reviewed JSON or CSV.

Word uploads are limited to 10 MB compressed and 10 MB expanded, with at most 1,000 archive members. Oversized archives are rejected before parsing.

The product uses the existing extraction and human-review validators. It records pathological T and N categories documented in the report. Model performance appears in the **Model performance** page. The current exploratory models were trained on machine targets, and tumor-size F1 is zero in their internal benchmark. Human source verification is required.

## Plans and usage

| Plan | Default included usage | Period |
| --- | ---: | --- |
| Trial | 10 extraction runs | 14 days |
| Business | 250 extraction runs | Stripe monthly billing period |
| Enterprise | 2,000 extraction runs | Stripe monthly billing period |

These defaults can be configured through `ONCOEXTRACT_PRODUCT_*_RUNS`. All three models are available on each plan. Each company has its own usage ledger. Selecting another model and extracting again consumes another run. The Stripe Price IDs determine subscription prices and currency.

## Configure Stripe test subscriptions

The application accepts Stripe test-mode keys and objects. Subscription state is reconciled from Stripe after checkout and from signed webhook events. [Stripe Checkout API](https://docs.stripe.com/api/checkout/sessions/create) · [Subscription webhooks](https://docs.stripe.com/billing/subscriptions/webhooks)

1. In your Stripe sandbox, create Business and Enterprise products with active, monthly recurring prices. Configure the customer portal for subscription management.
2. Put the test secret key and the two Price IDs in your local `.env` file using the names below.
3. Install and sign in to the Stripe CLI, then forward events to the local receiver. Keep the listener running. Its output supplies the signing secret for the local listener. [Stripe CLI](https://docs.stripe.com/cli)

```sh
stripe login
stripe listen --forward-to http://127.0.0.1:8502/stripe/webhook
```

Configure these local values:

```dotenv
ONCOEXTRACT_STRIPE_SECRET_KEY="your-test-secret-key" # pragma: allowlist secret
ONCOEXTRACT_STRIPE_WEBHOOK_SECRET="your-listener-signing-secret" # pragma: allowlist secret
ONCOEXTRACT_STRIPE_BUSINESS_PRICE_ID="your-business-price-id"
ONCOEXTRACT_STRIPE_ENTERPRISE_PRICE_ID="your-enterprise-price-id"
ONCOEXTRACT_PRODUCT_APP_URL="http://127.0.0.1:8500"
```

Start the webhook receiver in another terminal, then restart the product app after updating credentials.

```sh
make run-webhooks
```

In **Usage and subscription**, select a plan and open Stripe checkout. Use Stripe's documented test payment details for interactive testing. Returning to the app triggers authenticated subscription reconciliation. The customer portal supports the configured subscription-management features. [Stripe testing guide](https://docs.stripe.com/testing) · [Customer portal API](https://docs.stripe.com/api/customer_portal/sessions/create)

The receiver listens on `127.0.0.1:8502`, serves `/health`, and accepts signed events at `/stripe/webhook`. Set `ONCOEXTRACT_PRODUCT_WEBHOOK_PORT` and the CLI forwarding URL together when changing its port. A listener signing secret differs from a Dashboard endpoint secret. Checkout and portal links are created server-side for the signed-in company.

## Checks and operating scope

```sh
make lint
make coverage
```

Tests use synthetic reports, temporary databases and model artifacts, and mocked Stripe responses. They cover account separation, quotas, authentication, model integrity, payment reconciliation, and webhook signatures. A real Stripe sandbox checkout also requires your own credentials, configured prices, and event forwarding.

Local validation on December 1, 2026 passed 330 tests with 86.21% branch-aware core coverage, Ruff, mypy, and secret scanning. Live Chromium and Streamlit agent API checks exercised company registration and actual model inference using synthetic reports. Browser checks also covered all three model options, JSON downloads, PDF page verification, blank-page exclusion, subscription screens, benchmark display, and sign-out. GitHub Actions has not run for these local commits. Five existing PyMuPDF/SWIG deprecation warnings remain in the test output.

This localhost build is a commercial demonstration with local company-owner accounts. Before a company deployment, define supported research use and service terms, validate model performance, add verified organizational identity and account recovery, and establish encrypted transport, backups, retention, monitoring, and operational support. The local account registry and Streamlit sessions provide the behavior described here. The persistent dataset reviewer has its own private storage and review workflow. [Data and model card](MODEL_DATA_CARD.md)
