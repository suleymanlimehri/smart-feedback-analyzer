import json
import os
import random
import time
from typing import Literal

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart Feedback Analyzer",
    page_icon="📊",
    layout="wide",
)

load_dotenv()


# =========================================================
# 2. GEMINI CONFIGURATION
# =========================================================

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not api_key:
    st.error("GEMINI_API_KEY tapılmadı. Layihənin əsas qovluğundakı .env faylını yoxlayın.")
    st.stop()

if not model_name:
    st.error("GEMINI_MODEL tapılmadı. .env faylında model adını yoxlayın.")
    st.stop()

client = genai.Client(api_key=api_key)


# =========================================================
# 3. STRUCTURED AI RESPONSE
# =========================================================

class FeedbackAnalysis(BaseModel):
    sentiment: Literal["Positive", "Neutral", "Negative"]
    topics: list[
        Literal["Price", "Service", "Quality", "Delivery"]
    ] = Field(default_factory=list)
    sarcasm_detected: bool
    explanation: str
    confidence: float = Field(ge=0, le=1)


# =========================================================
# 4. FEEDBACK ANALYSIS
# =========================================================

def analyze_feedback(feedback):
    """Analyze one customer review with Gemini and return validated data."""

    if not feedback or not feedback.strip():
        raise ValueError("Rəy boş ola bilməz.")

    prompt = f"""
You are an expert customer feedback analyst.

Analyze this customer review:
{feedback}

Return the following:
- sentiment: exactly one of Positive, Neutral, Negative
- topics: all relevant topics from Price, Service, Quality, Delivery
- sarcasm_detected: true or false
- explanation: a short explanation in Azerbaijani
- confidence: a model-estimated number from 0 to 1

Rules:
- Understand the full meaning and context, not just individual words.
- Consider mixed opinions and select the dominant overall sentiment.
- Detect possible irony or sarcasm from context.
- Do not invent details that are not present in the review.
- Return structured data only.
"""

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": FeedbackAnalysis,
                    "temperature": 0.1,
                },
            )

            if response.parsed:
                parsed = response.parsed
                if hasattr(parsed, "model_dump"):
                    return parsed.model_dump()
                return FeedbackAnalysis.model_validate(parsed).model_dump()

            if response.text:
                return FeedbackAnalysis.model_validate_json(
                    response.text
                ).model_dump()

            raise ValueError("Gemini boş cavab qaytardı.")

        except Exception as error:
            message = str(error).upper()
            temporary_error = any(
                code in message
                for code in (
                    "503",
                    "UNAVAILABLE",
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "INTERNAL",
                )
            )

            if temporary_error and attempt < 2:
                time.sleep((2 ** attempt) + random.uniform(0, 1))
            else:
                raise


# =========================================================
# 5. SESSION HISTORY + OLD DATA COMPATIBILITY
# =========================================================

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

# Normalize any older records already stored in this Streamlit session.
def normalize_record(record: dict) -> dict:
    """Convert older record formats into the current column structure."""

    sentiment = record.get("Sentiment", record.get("sentiment", "Error"))
    if sentiment in ("Olumlu", "Olumlu "):
        sentiment = "Positive"
    elif sentiment in ("Nötr", "Notr", "Neytral"):
        sentiment = "Neutral"
    elif sentiment in ("Olumsuz", "Olumsuz "):
        sentiment = "Negative"

    status = record.get("Status", record.get("Durum", record.get("status")))
    if status is None:
        status = "Failed" if sentiment == "Error" else "Success"

    if status in ("Başarılı", "Basarili", "Başarılı "):
        status = "Success"
    elif status in ("Başarısız", "Basarisiz", "Failed"):
        status = "Failed"

    topics = record.get("Topics", record.get("topics", ""))
    if isinstance(topics, list):
        topics = ", ".join(str(item) for item in topics)

    return {
        "Review": record.get("Review", record.get("review", "")),
        "Sentiment": sentiment,
        "Topics": topics or "",
        "Sarcasm": record.get(
            "Sarcasm",
            record.get("sarcasm_detected", record.get("Sarcasm detected", False)),
        ),
        "Explanation": record.get(
            "Explanation",
            record.get("explanation", ""),
        ),
        "Confidence": record.get(
            "Confidence",
            record.get("confidence", 0),
        ),
        "Status": status,
    }


st.session_state.analysis_history = [
    normalize_record(item)
    for item in st.session_state.analysis_history
    if isinstance(item, dict)
]


# =========================================================
# 6. HEADER
# =========================================================

st.title("📊 Smart Feedback Analyzer")
st.markdown(
    """
    Müştəri rəylərini süni intellekt vasitəsilə analiz edin.
    Sistem rəylərin emosional tonunu, əsas mövzularını və mümkün
    sarkazm hallarını müəyyən edir.
    """
)
st.divider()


# =========================================================
# 7. SIDEBAR
# =========================================================

with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("### Analysis Information")
    st.write("**AI Model:** Gemini")
    st.write("**Framework:** Streamlit")
    st.write("**Language:** Azerbaijani")
    st.divider()

    st.markdown("### Session History")
    st.caption(
        f"Bu sessiyada saxlanılan rəylər: "
        f"{len(st.session_state.analysis_history)}"
    )

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.analysis_history = []
        st.rerun()


# =========================================================
# 8. INPUT
# =========================================================

st.subheader("📝 Customer Feedback")
feedback_text = st.text_area(
    "Müştəri rəylərini daxil edin (hər sətirdə bir rəy):",
    height=180,
    placeholder=(
        "Məhsulun keyfiyyəti çox yaxşıdır.\n"
        "Çatdırılma çox gecikdi.\n"
        "Qiymət xidmətə uyğun deyil."
    ),
    key="feedback_input",
)

analyze_button = st.button(
    "🚀 Analyze Feedback",
    type="primary",
    use_container_width=True,
)


# =========================================================
# 9. BATCH ANALYSIS
# =========================================================

if analyze_button:
    feedback_list = [
        line.strip()
        for line in feedback_text.splitlines()
        if line.strip()
    ]

    if not feedback_list:
        st.warning("Zəhmət olmasa, ən azı bir rəy daxil edin.")
    else:
        new_results = []
        progress_bar = st.progress(0)
        status_text = st.empty()

        for index, feedback in enumerate(feedback_list):
            status_text.write(
                f"Analiz edilir: {index + 1}/{len(feedback_list)}"
            )

            try:
                result = analyze_feedback(feedback)

                new_results.append(
                    {
                        "Review": feedback,
                        "Sentiment": result["sentiment"],
                        "Topics": ", ".join(result["topics"]),
                        "Sarcasm": result["sarcasm_detected"],
                        "Explanation": result["explanation"],
                        "Confidence": result["confidence"],
                        "Status": "Success",
                    }
                )

            except Exception as error:
                new_results.append(
                    {
                        "Review": feedback,
                        "Sentiment": "Error",
                        "Topics": "",
                        "Sarcasm": False,
                        "Explanation": str(error),
                        "Confidence": 0.0,
                        "Status": "Failed",
                    }
                )

            progress_bar.progress((index + 1) / len(feedback_list))

        # Extend preserves all earlier results in this session.
        st.session_state.analysis_history.extend(new_results)
        status_text.success("Analiz prosesi tamamlandı.")
        st.rerun()


# =========================================================
# 10. DASHBOARD
# =========================================================

if st.session_state.analysis_history:
    st.divider()
    st.header("📈 Analysis Dashboard")

    # Build a clean DataFrame from the normalized history.
    df = pd.DataFrame(st.session_state.analysis_history)

    # Defensive fallback in case an older record is missing a field.
    required_columns = [
        "Review",
        "Sentiment",
        "Topics",
        "Sarcasm",
        "Explanation",
        "Confidence",
        "Status",
    ]

    for column in required_columns:
        if column not in df.columns:
            df[column] = ""

    df["Status"] = df["Status"].fillna("Success")
    df["Sentiment"] = df["Sentiment"].fillna("Error")
    df["Topics"] = df["Topics"].fillna("")
    df["Review"] = df["Review"].fillna("")
    df["Explanation"] = df["Explanation"].fillna("")
    df["Confidence"] = pd.to_numeric(
        df["Confidence"], errors="coerce"
    ).fillna(0.0)

    successful_df = df[df["Status"] == "Success"].copy()

    total_reviews = len(df)
    positive_count = int((successful_df["Sentiment"] == "Positive").sum())
    neutral_count = int((successful_df["Sentiment"] == "Neutral").sum())
    negative_count = int((successful_df["Sentiment"] == "Negative").sum())
    failed_count = int((df["Status"] == "Failed").sum())

    # Metrics are displayed in the main dashboard, not prominently in the sidebar.
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Total Reviews", total_reviews)
    metric2.metric("Positive", positive_count)
    metric3.metric("Neutral", neutral_count)
    metric4.metric("Negative", negative_count)

    if failed_count:
        st.warning(
            f"{failed_count} rəyin analizi uğursuz oldu. "
            "Bu rəylər ümumi sayda göstərilir, sentiment statistikasına daxil edilmir."
        )

    st.divider()

    # -----------------------------------------------------
    # CHARTS
    # -----------------------------------------------------

    if not successful_df.empty:
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("Sentiment Distribution")

            sentiment_data = (
                successful_df["Sentiment"]
                .value_counts()
                .rename_axis("Sentiment")
                .reset_index(name="Count")
            )

            sentiment_fig = px.pie(
                sentiment_data,
                names="Sentiment",
                values="Count",
                hole=0.45,
                title="Customer Sentiment",
            )
            st.plotly_chart(sentiment_fig, use_container_width=True)

        with chart_col2:
            st.subheader("Topic Distribution")

            topic_list = []
            for topics in successful_df["Topics"]:
                if topics:
                    topic_list.extend(
                        topic.strip()
                        for topic in str(topics).split(",")
                        if topic.strip()
                    )

            if topic_list:
                topic_data = (
                    pd.Series(topic_list, name="Topic")
                    .value_counts()
                    .rename_axis("Topic")
                    .reset_index(name="Count")
                )

                topic_fig = px.bar(
                    topic_data,
                    x="Topic",
                    y="Count",
                    title="Most Discussed Topics",
                )
                st.plotly_chart(topic_fig, use_container_width=True)
            else:
                st.info("Mövzu məlumatı mövcud deyil.")
    else:
        st.info("Qrafiklər üçün uğurlu analiz nəticəsi yoxdur.")

    st.divider()

    # -----------------------------------------------------
    # ANALYSIS HISTORY
    # -----------------------------------------------------

    st.subheader("📋 Analysis History")
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
    )

    # -----------------------------------------------------
    # DETAILED RESULTS
    # -----------------------------------------------------

    st.subheader("🔍 Detailed Results")

    for row_number, (_, row) in enumerate(df.iloc[::-1].iterrows(), start=1):
        review_text = str(row["Review"])
        short_review = (
            review_text[:80] + "..."
            if len(review_text) > 80
            else review_text
        )

        with st.expander(f"Review {len(df) - row_number + 1}: {short_review}"):
            st.write(f"**Sentiment:** {row['Sentiment']}")
            st.write(f"**Topics:** {row['Topics'] or 'None'}")
            st.write(
                "**Sarcasm detected:** "
                f"{'Yes' if bool(row['Sarcasm']) else 'No'}"
            )
            st.write(f"**Explanation:** {row['Explanation']}")
            st.write(f"**Confidence:** {float(row['Confidence']):.2f}")
            st.write(f"**Status:** {row['Status']}")

    st.divider()

    # -----------------------------------------------------
    # EXPORT
    # -----------------------------------------------------

    st.subheader("📥 Export Results")
    download_col1, download_col2 = st.columns(2)

    with download_col1:
        csv_data = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Download CSV",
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
            "⬇️ Download JSON",
            data=json_data,
            file_name="feedback_analysis.json",
            mime="application/json",
            use_container_width=True,
        )

else:
    st.info(
        "Hələ analiz edilmiş rəy yoxdur. "
        "Başlamaq üçün yuxarıdakı xanaya rəyləri daxil edin."
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()
st.caption(
    "Smart Feedback Analyzer | AI-powered Customer Feedback Analysis"
)
