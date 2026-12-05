import json
import os
import time
from typing import Literal

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


st.set_page_config(
    page_title="Smart Feedback Analyzer",
    page_icon="📊",
    layout="wide",
)

load_dotenv()


api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not api_key:
    st.error(
        "GEMINI_API_KEY tapılmadı. Layihənin əsas qovluğunda "
        ".env faylı yaradın və API açarınızı ora əlavə edin."
    )
    st.stop()

client = genai.Client(api_key=api_key)


class FeedbackAnalysis(BaseModel):
    sentiment: Literal["Positive", "Neutral", "Negative"]
    topics: list[
        Literal["Price", "Service", "Quality", "Delivery"]
    ] = Field(default_factory=list)
    sarcasm_detected: bool
    explanation: str
    confidence: float = Field(ge=0, le=1)


def analyze_feedback(feedback: str) -> dict:
    """Analyze one customer review with Gemini and return validated data."""

    if not feedback or not feedback.strip():
        raise ValueError("Rəy boş ola bilməz.")

    prompt = f"""
You are an expert customer feedback analyst.

Analyze this customer review:
{feedback}

Return:
- sentiment: exactly one of Positive, Neutral, Negative
- topics: all relevant topics from Price, Service, Quality, Delivery
- sarcasm_detected: true or false
- explanation: a short explanation in Azerbaijani
- confidence: a number from 0 to 1

Rules:
- Understand the full meaning and context, not just individual words.
- Consider mixed opinions and select the dominant overall sentiment.
- Detect possible irony or sarcasm from context.
- Sarcasm is likely when positive words describe a clearly negative experience.
- Example: "Əla, sifarişim cəmi 3 həftəyə gəldi!" is negative sarcasm about delivery.
- Example: "Möhtəşəm xidmət! Müştəriyə heç kim cavab vermir." is negative sarcasm about service.
- A mixed opinion is not necessarily sarcasm.
- When sarcasm is detected, classify sentiment according to the intended meaning.
- Do not invent details that are not present in the review.
- Return structured data only.
"""

    last_error = None

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=FeedbackAnalysis,
                    temperature=0.2,
                ),
            )

            # Gemini bəzən parsed obyektini birbaşa qaytarır.
            parsed = getattr(response, "parsed", None)

            if parsed is not None:
                if isinstance(parsed, FeedbackAnalysis):
                    result = parsed
                else:
                    result = FeedbackAnalysis.model_validate(parsed)
            else:
                # response.text bəzi hallarda boş ola və ya ValueError verə bilər.
                response_text = None

                try:
                    response_text = response.text
                except (AttributeError, ValueError):
                    response_text = None

                # Ehtiyat variant: mətni candidates daxilindən götür.
                if not response_text:
                    try:
                        candidates = getattr(response, "candidates", None) or []
                        for candidate in candidates:
                            content = getattr(candidate, "content", None)
                            parts = getattr(content, "parts", None) or []
                            for part in parts:
                                part_text = getattr(part, "text", None)
                                if part_text:
                                    response_text = part_text
                                    break
                            if response_text:
                                break
                    except (AttributeError, TypeError):
                        response_text = None

                if not response_text:
                    raise ValueError(
                        "Gemini boş və ya oxuna bilməyən cavab qaytardı. "
                        "API cavabını və model adını yoxlayın."
                    )

                result = FeedbackAnalysis.model_validate_json(response_text)

            return result.model_dump()

        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Gemini API analiz xətası: {last_error}")


def normalize_record(record: dict) -> dict:
    """Convert older record formats into the current column structure."""

    sentiment = record.get("sentiment", record.get("Sentiment", "Neutral"))
    sentiment = str(sentiment).capitalize()
    if sentiment not in ("Positive", "Neutral", "Negative"):
        sentiment = "Neutral"

    topics = record.get("topics", record.get("Topics", []))
    if isinstance(topics, str):
        try:
            topics = json.loads(topics)
        except (json.JSONDecodeError, TypeError):
            topics = [item.strip() for item in topics.split(",") if item.strip()]
    if not isinstance(topics, list):
        topics = []

    return {
        "review": record.get("review", record.get("Review", "")),
        "sentiment": sentiment,
        "topics": topics,
        "sarcasm_detected": bool(
            record.get("sarcasm_detected", record.get("Sarcasm", False))
        ),
        "explanation": record.get("explanation", record.get("Explanation", "")),
        "confidence": float(record.get("confidence", record.get("Confidence", 0)) or 0),
    }



if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []


def save_result(review: str, result: dict) -> dict:
    record = normalize_record({"review": review, **result})
    st.session_state.analysis_history.append(record)
    return record


st.title("📊 Smart Feedback Analyzer")
st.markdown(
    "Müştəri rəylərini süni intellekt vasitəsilə analiz edin. "
    "Sistem rəylərin emosional tonunu, əsas mövzularını və mümkün "
    "sarkazm hallarını müəyyən edir."
)
st.caption(f"İstifadə olunan AI modeli: {model_name}")

input_mode = st.radio(
    "Analiz rejimini seçin",
    ["Tək rəy", "Toplu analiz"],
    horizontal=True,
)

if input_mode == "Tək rəy":
    review_text = st.text_area(
        "Müştəri rəyini daxil edin",
        placeholder="Məsələn: Məhsulun keyfiyyəti çox yaxşıdır, amma çatdırılma gecikdi.",
        height=130,
    )

    if st.button("🔍 Rəyi analiz et", type="primary", use_container_width=True):
        if not review_text.strip():
            st.warning("Zəhmət olmasa, əvvəlcə rəy daxil edin.")
        else:
            with st.spinner("Süni intellekt rəyi analiz edir..."):
                try:
                    result = analyze_feedback(review_text)
                    record = save_result(review_text, result)
                    st.success("Rəy uğurla analiz edildi.")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Sentiment", record["sentiment"])
                    col2.metric(
                        "Sarkazm",
                        "Aşkarlandı" if record["sarcasm_detected"] else "Aşkar edilmədi",
                    )
                    col3.metric("Etibarlılıq", f'{record["confidence"]:.0%}')

                    st.write("**Mövzular:**")
                    if record["topics"]:
                        st.write(", ".join(record["topics"]))
                    else:
                        st.write("Mövzu müəyyən edilmədi.")

                    st.write("**İzah:**")
                    st.write(record["explanation"])

                except Exception as error:
                    st.error(f"Analiz zamanı xəta baş verdi: {error}")


else:
    batch_text = st.text_area(
        "Rəyləri daxil edin (hər sətirdə bir rəy)",
        placeholder=(
            "Məhsulun keyfiyyəti əladır.\n"
            "Çatdırılma çox gecikdi.\n"
            "Müştəri xidmətləri cavab vermir."
        ),
        height=220,
    )

    if st.button("📚 Bütün rəyləri analiz et", type="primary", use_container_width=True):
        reviews = [line.strip() for line in batch_text.splitlines() if line.strip()]

        if not reviews:
            st.warning("Zəhmət olmasa, ən azı bir rəy daxil edin.")
        else:
            progress = st.progress(0)
            status = st.empty()
            completed = 0
            errors = []

            for index, review in enumerate(reviews):
                status.write(f"{index + 1}/{len(reviews)} rəy analiz edilir...")
                try:
                    result = analyze_feedback(review)
                    save_result(review, result)
                    completed += 1
                except Exception as error:
                    errors.append(f"{review[:70]} — {error}")

                progress.progress((index + 1) / len(reviews))

            status.empty()
            st.success(f"{completed} rəy uğurla analiz edildi.")

            if errors:
                with st.expander(f"{len(errors)} rəy analiz edilə bilmədi"):
                    for error in errors:
                        st.write(error)



st.divider()
st.header("📈 Analiz statistikası")

if st.session_state.analysis_history:
    df = pd.DataFrame(st.session_state.analysis_history)

    total = len(df)
    positive_count = int((df["sentiment"] == "Positive").sum())
    neutral_count = int((df["sentiment"] == "Neutral").sum())
    negative_count = int((df["sentiment"] == "Negative").sum())
    sarcasm_count = int(df["sarcasm_detected"].sum())

    metric1, metric2, metric3, metric4, metric5 = st.columns(5)
    metric1.metric("Ümumi analiz", total)
    metric2.metric("Müsbət", positive_count)
    metric3.metric("Neytral", neutral_count)
    metric4.metric("Mənfi", negative_count)
    metric5.metric("Sarkazm", sarcasm_count)

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        sentiment_df = (
            df["sentiment"]
            .value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Count")
        )
        fig_sentiment = px.pie(
            sentiment_df,
            names="Sentiment",
            values="Count",
            title="Rəylərin sentiment bölgüsü",
            hole=0.35,
        )
        st.plotly_chart(fig_sentiment, use_container_width=True)

    with chart_col2:
        topic_rows = []
        for topics in df["topics"]:
            for topic in topics:
                topic_rows.append({"Topic": topic})

        if topic_rows:
            topic_df = pd.DataFrame(topic_rows)
            topic_counts = (
                topic_df["Topic"]
                .value_counts()
                .rename_axis("Topic")
                .reset_index(name="Count")
            )
            fig_topics = px.bar(
                topic_counts,
                x="Topic",
                y="Count",
                title="Əsas mövzular üzrə bölgü",
                text="Count",
            )
            st.plotly_chart(fig_topics, use_container_width=True)
        else:
            st.info("Mövzu statistikası üçün məlumat yoxdur.")


    st.subheader("📋 Analiz tarixçəsi")

    display_df = df.copy()
    display_df["topics"] = display_df["topics"].apply(
        lambda values: ", ".join(values) if values else "—"
    )
    display_df["sarcasm_detected"] = display_df["sarcasm_detected"].map(
        {True: "Bəli", False: "Xeyr"}
    )
    display_df["confidence"] = display_df["confidence"].map(
        lambda value: f"{value:.0%}"
    )
    display_df = display_df.rename(
        columns={
            "review": "Rəy",
            "sentiment": "Sentiment",
            "topics": "Mövzular",
            "sarcasm_detected": "Sarkazm",
            "explanation": "İzah",
            "confidence": "Etibarlılıq",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)


    st.subheader("📥 Nəticələri yüklə")
    download_col1, download_col2, clear_col = st.columns(3)

    with download_col1:
        csv_data = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ CSV yüklə",
            data=csv_data,
            file_name="feedback_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with download_col2:
        json_data = json.dumps(
            df.to_dict(orient="records"),
            ensure_ascii=False,
            indent=4,
        )
        st.download_button(
            "⬇️ JSON yüklə",
            data=json_data,
            file_name="feedback_analysis.json",
            mime="application/json",
            use_container_width=True,
        )

    with clear_col:
        if st.button("🗑️ Tarixçəni təmizlə", use_container_width=True):
            st.session_state.analysis_history = []
            st.rerun()

else:
    st.info(
        "Hələ analiz edilmiş rəy yoxdur. "
        "Başlamaq üçün yuxarıdakı xanaya rəy daxil edin."
    )


st.divider()
st.caption(
    "Smart Feedback Analyzer | AI-powered Customer Feedback Analysis"
)
