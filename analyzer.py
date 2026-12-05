
import os
import time
import random

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import Literal


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY tapılmadı.")

client = genai.Client(api_key=API_KEY)


class FeedbackAnalysis(BaseModel):
    sentiment: Literal["Positive", "Neutral", "Negative"]

    topics: list[
        Literal["Price", "Service", "Quality", "Delivery"]
    ] = Field(description="Topics found in the feedback")

    sarcasm_detected: bool

    explanation: str

    confidence: float = Field(ge=0, le=1)


def analyze_feedback(feedback: str) -> FeedbackAnalysis:

    if not feedback or not feedback.strip():
        raise ValueError("Rəy mətni boş ola bilməz.")

    prompt = f"""
    You are an expert customer feedback analyzer.

    Analyze the following customer feedback.

    Rules:
    1. Determine sentiment: Positive, Neutral or Negative.
    2. Identify relevant topics: Price, Service, Quality, Delivery.
    3. Detect sarcasm and irony using full context.
    4. Balanced positive and negative opinions mean Neutral.
    5. Do not invent information.
    6. Write explanation in Azerbaijani.
    7. Confidence must be between 0 and 1.
    8. Confidence is an estimate, not a calibrated probability.

    CUSTOMER FEEDBACK:
    {feedback}
    """

    for attempt in range(3):

        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=FeedbackAnalysis,
                    temperature=0.1
                )
            )

            if response.parsed is not None:
                return FeedbackAnalysis.model_validate(
                    response.parsed
                )

            if response.text:
                return FeedbackAnalysis.model_validate_json(
                    response.text
                )

            raise ValueError("Model boş cavab qaytardı.")

        except Exception as error:

            error_text = str(error)

            retryable = (
                "503" in error_text
                or "UNAVAILABLE" in error_text
                or "429" in error_text
                or "RESOURCE_EXHAUSTED" in error_text
            )

            if retryable and attempt < 2:

                wait_time = (2 ** (attempt + 1)) + random.random()

                print(
                    f"Gemini serveri məşğuldur. "
                    f"{wait_time:.1f} saniyə sonra yenidən yoxlanılır..."
                )

                time.sleep(wait_time)
                continue

            raise RuntimeError(
                f"Rəyin analizi zamanı xəta baş verdi: {error}"
            ) from error

    raise RuntimeError("Analiz uğursuz oldu.")
