# Company extraction workspace

The company workspace runs locally or behind HTTPS. It supports account registration, model selection, document verification, human answer review, usage tracking, and Stripe test subscriptions. [Hosting guide](HOSTING.md)

## Configure and run

Use Python 3.13, Tesseract, and the locked project environment. Configure paths in the untracked `.env` file. The settings in `.env.example` describe each product and Stripe variable.

Set `ONCOEXTRACT_PRODUCT_MODEL_MANIFEST` to a private JSON file following `configs/product-models.example.json`. Each model entry identifies a trusted artifact and the SHA-256 of its exact bytes. Compute an artifact's digest with `shasum -a 256 /private/path/to/model.joblib`. The optional evaluation path points to aggregate metrics. The server verifies artifact bytes before deserialization.

```sh
make setup
make run-product
```

Open http://127.0.0.1:8500. Sign in from the dedicated sign-in page or select **Create an account** to register. Both actions open the workbench, where **Load sample report** starts a demonstration. Sign out to return to the sign-in page. Each company workspace has one owner account. Passwords are hashed with scrypt. Sessions expire after eight hours by default.

Account, billing, and extraction usage metadata lives in `ONCOEXTRACT_PRODUCT_DB_PATH`, under the private product state directory. Reports, PDF images, source text, and answers stay in session memory. The report is cleared on sign-out, on replacement, or after 30 minutes of inactivity. Keep downloaded exports private.

## Extract and review

1. Upload a PDF, text, Word document, or image, or paste approved report text. A bundled synthetic example is available for demonstration.
2. Verify the text. For PDFs, use **Enlarge page** when you need a closer look. Accept each page or explicitly exclude it as blank. Verify the page again after editing it.
3. Select **Logistic regression**, **Linear SVM**, or **XGBoost**, then run extraction. Each successful model run uses one extraction credit. Failed inference releases its reserved credit. Quotas include in-flight runs and are enforced in the account service.
4. Inspect the four field values, documentation statuses, and exact evidence. Select a quote to locate it in the verified source. Download the machine draft as JSON when needed.
5. Open **Review field** for each field. Choose **Correct** to apply edited values, statuses, evidence, or alternatives. Select **Complete answer review** to validate all four decisions and enable reviewed JSON and CSV downloads.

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
stripe listen --forward-to http://127.0.0.1:8500/api/stripe/webhook
```

Configure these local values:

```dotenv
ONCOEXTRACT_STRIPE_SECRET_KEY="your-test-secret-key" # pragma: allowlist secret
ONCOEXTRACT_STRIPE_WEBHOOK_SECRET="your-listener-signing-secret" # pragma: allowlist secret
ONCOEXTRACT_STRIPE_BUSINESS_PRICE_ID="your-business-price-id"
ONCOEXTRACT_STRIPE_ENTERPRISE_PRICE_ID="your-enterprise-price-id"
ONCOEXTRACT_PRODUCT_APP_URL="http://127.0.0.1:8500"
```

Restart the product app after updating credentials. In **Usage & plans**, select a plan and open Stripe checkout. Use Stripe's documented test payment details. Returning to the app triggers authenticated subscription reconciliation. [Stripe testing guide](https://docs.stripe.com/testing) · [Customer portal API](https://docs.stripe.com/api/customer_portal/sessions/create)

The browser app serves the signed webhook endpoint on the same origin. Use the signing secret from the Stripe CLI for local forwarding and the endpoint secret from the Stripe Dashboard for a hosted URL. The previous Streamlit company interface and its separate webhook receiver remain available with `make run-product-streamlit` and `make run-webhooks`.

## Checks and operating scope

```sh
make lint
make coverage
```

Tests use synthetic reports, temporary databases and model artifacts, and mocked Stripe responses. They cover account separation, quotas, authentication, model integrity, payment reconciliation, and webhook signatures. A real Stripe sandbox checkout also requires your own credentials, configured prices, and event forwarding.

For company pilots, validate model performance for the intended reports, restrict access to approved users, and configure persistent storage, HTTPS, backups, and support. Use the sample-only policy for public demonstrations. [Hosting guide](HOSTING.md) · [Data and model card](MODEL_DATA_CARD.md)
