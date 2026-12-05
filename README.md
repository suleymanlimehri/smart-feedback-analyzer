# Smart Feedback Analyzer

AI-powered customer feedback analysis built with Python, Streamlit, Google Gemini, Pydantic, Pandas, and Plotly.

## Project overview

Smart Feedback Analyzer uses a Gemini language model to analyze customer reviews. It identifies the overall sentiment, relevant topics, possible sarcasm, and provides a short explanation in Azerbaijani.

The application supports both single-review analysis and batch analysis.

## Features

- Analyze one customer review.
- Analyze multiple reviews entered one per line.
- Classify sentiment as `Positive`, `Neutral`, or `Negative`.
- Identify relevant topics: `Price`, `Service`, `Quality`, and `Delivery`.
- Detect possible sarcasm using the context of the review.
- Provide an Azerbaijani explanation and a model-estimated confidence score.
- Display analysis history, sentiment counts, and charts during the current Streamlit session.
- Export analysis results as CSV or JSON.

> **Confidence note:** The confidence score is estimated by the model. It is not a statistically calibrated probability.

## Technologies

- **Python** — application logic.
- **Google Gemini API** — contextual review analysis and structured responses.
- **Streamlit** — interactive web interface.
- **Pydantic** — validation of the structured AI response.
- **Pandas** — handling analysis results.
- **Plotly** — dashboard charts.
- **python-dotenv** — loading API configuration from `.env`.

Gemini was selected because the task requires understanding context, mixed sentiment, and possible sarcasm. A generative model can interpret natural-language reviews without training a custom classifier. Its predictions still need to be evaluated against human-labelled examples.

## Requirements

- Python 3.10 or newer
- A Google Gemini API key
- Internet access while requesting Gemini analysis

## Setup

### 1. Open the project folder

Open a terminal in the folder containing `app.py`.

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API key

Create a file named `.env` in the project root and add:

```env
GEMINI_API_KEY=your_real_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Replace `your_real_api_key` with your own Gemini API key. The application uses `gemini-2.5-flash` by default when `GEMINI_MODEL` is not set.

**Security:** Never publish your API key, upload `.env` to GitHub, or include it in screenshots. Keep `.env` excluded through `.gitignore`.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Streamlit will provide a local address to open the application in a browser.

## How to use

### Single-review analysis

1. Select **Tək rəy**.
2. Enter a customer review.
3. Click **Rəyi analiz et**.
4. Review the sentiment, topics, sarcasm result, confidence estimate, and explanation.

### Batch analysis

1. Select **Toplu analiz**.
2. Enter one review per line.
3. Click **Bütün rəyləri analiz et**.
4. The application sends the review list to Gemini in one batch request and displays the results in the dashboard.

Numbered lines such as `1) Review text` or `2. Review text` are also accepted; the numbering is removed before analysis.

## Output structure

Each successfully analyzed review contains:

```json
{
  "sentiment": "Negative",
  "topics": ["Delivery", "Service"],
  "sarcasm_detected": false,
  "explanation": "Rəydə çatdırılmanın gecikməsi və xidmətlə bağlı narazılıq bildirilir.",
  "confidence": 0.91
}
```

The values above are an example of the output format, not a measured model result.

## Sarcasm handling

The analysis prompt asks Gemini to consider the full context instead of relying on individual positive or negative words. For example, praise that clearly describes a poor experience may indicate sarcasm.

Sarcasm can be difficult to identify reliably, particularly in short reviews, mixed opinions, and culturally specific expressions. The application therefore displays the model's decision and explanation; sarcasm detection is not guaranteed to be correct.

## API limits and troubleshooting

The application depends on the availability and usage limits of the Gemini API. Requests may fail even when the application code is working correctly.

### `429 RESOURCE_EXHAUSTED`

This response generally indicates that a Gemini API quota or rate limit has been reached. Depending on the selected model and API plan, limits may apply to requests per minute, requests per day, or tokens.

Possible symptoms include:
- A review cannot be analyzed.
- Batch analysis stops and displays an API error.
- The error message includes `429`, `RESOURCE_EXHAUSTED`, or a quota-limit explanation.

What to do:
1. Read the full error message; it may indicate which quota was reached and when it may become available again.
2. If a daily quota has been exhausted, wait until the quota resets and try again.
3. Check the model and its current usage limits in the Google AI Studio / Gemini API account.
4. Avoid repeatedly submitting the same request while the quota remains exhausted.

### Why batch analysis uses one request

An earlier batch approach sent a separate Gemini API request for each review. This could consume the available request quota quickly. The current batch implementation sends all entered reviews in a single Gemini request and asks for one structured result per review.

This reduces the number of API requests for a batch, but it does **not** remove Gemini API limits. A batch request can still fail if the account's quota is exhausted, the request is too large, or the selected model's limits are reached. Single-review analysis also uses the Gemini API and remains subject to its limits.

### Other possible causes

If analysis still fails after the quota is available, check:
- The `.env` file exists in the same project folder as `app.py`.
- `GEMINI_API_KEY` is correct and active.
- The configured model name is available to the API key.
- The computer has an active internet connection.
- The full error message returned by Gemini.

An API quota error should not automatically be treated as a Python or Streamlit code error.

## Evaluation approach

Do not claim model accuracy without running a labelled evaluation.

A suitable evaluation procedure is:

1. Create a representative set of customer reviews.
2. Have a human label each review with the expected sentiment and topics.
3. Run the same reviews through the application.
4. Compare predictions with the human labels.
5. Report accuracy, precision, recall, F1-score, and a confusion matrix.
6. Inspect errors, especially mixed sentiment, irony, short reviews, and ambiguous wording.

Report only metrics calculated from actual test results. Do not invent scores.

## Technical decisions and limitations

- Gemini is used for contextual natural-language analysis rather than a separately trained machine-learning classifier.
- Pydantic validates the structured response returned by Gemini.
- Batch analysis uses one Gemini API request for the full list of reviews to reduce request usage.
- The batch response is expected to contain one result per submitted review in the same order.
- The application retries an analysis request after an exception, but retries cannot bypass exhausted API quotas.
- Analysis history is held in Streamlit session state. It is intended for the current session and is not a permanent database.
- CSV and JSON exports allow users to save analysis results.
- Model output can vary. Human-labelled evaluation is required before making claims about production accuracy.
- The API key must remain private and must never be committed to GitHub.

## Suggested GitHub checklist

Before pushing the project, check that `.env` and the virtual environment folder are not included:

```bash
git init
git add .
git status
```

Then commit and push using the URL of the repository you created:

```bash
git commit -m "Build Smart Feedback Analyzer"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```
