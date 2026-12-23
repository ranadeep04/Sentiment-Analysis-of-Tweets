
from fastapi import FastAPI, UploadFile, File, Body
from fastapi.middleware.cors import CORSMiddleware
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import torch
import pandas as pd
import re
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
import requests

from io import StringIO


app = FastAPI()


# =============================
# CORS
# =============================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://ranadeep04.github.io"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================
# LOAD MODEL
# =============================

MODEL_NAME = "PattimaniM/updated_sentiment"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME
)

model.eval()

labels = {
    0: "Negative 😡",
    1: "Neutral 😐",
    2: "Positive 😊"
}


# =============================
# CLEAN TEXT
# =============================

def clean_text(text):

    text = str(text)

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# =============================
# TEXT COLUMN DETECTOR
# =============================

def detect_text_column(df):

    preferred_columns = [
        "review_text",
        "tweet_text",
        "original_text",
        "tweet",
        "text",
        "review",
        "comment",
        "content",
        "message",
        "feedback",
        "post"
    ]

    columns = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    for name in preferred_columns:

        if name in columns:
            return columns[name]

    best_col = None
    best_score = 0

    for col in df.columns:

        name = str(col).strip().lower()

        if any(word in name for word in ["id", "index", "number"]):
            continue

        try:

            sample = df[col].dropna().astype(str).head(50)

            if len(sample) == 0:
                continue

            avg_len = sample.str.len().mean()

            if avg_len > best_score:
                best_score = avg_len
                best_col = col

        except Exception:
            continue

    return best_col


# =============================
# TOPIC DETECTION
# =============================

def detect_topic(text):

    text = str(text).lower()

    if any(w in text for w in [
        "price", "pricing", "cost", "expensive",
        "cheap", "offer", "discount"
    ]):
        return "Pricing"

    elif any(w in text for w in [
        "delivery", "shipping", "late", "delay",
        "courier", "order", "shipment"
    ]):
        return "Delivery"

    elif any(w in text for w in [
        "quality", "product", "broken",
        "damaged", "defective", "material"
    ]):
        return "Product Quality"

    elif any(w in text for w in [
        "support", "service", "customer",
        "help", "refund", "staff"
    ]):
        return "Customer Service"

    elif any(w in text for w in [
        "app", "website", "login", "bug",
        "error", "payment"
    ]):
        return "Technical/App Issues"

    elif any(w in text for w in [
        "movie", "film", "cinema",
        "actor", "actress", "director"
    ]):
        return "Films"

    elif any(w in text for w in [
        "music", "song", "album", "singer", "band"
    ]):
        return "Music"

    elif any(w in text for w in [
        "doctor", "clinic", "physician", "appointment"
    ]):
        return "Doctor"

    elif any(w in text for w in [
        "health", "hospital", "medicine",
        "disease", "treatment"
    ]):
        return "Health"

    elif any(w in text for w in [
        "shopping", "buy", "purchase",
        "store", "checkout"
    ]):
        return "Shopping"

    elif any(w in text for w in [
        "finance", "bank", "loan",
        "credit", "investment"
    ]):
        return "Finance"

    else:
        return "General"


# =============================
# SENTIMENT PIPELINE
# =============================

def analyze_dataframe(df):

    text_column = detect_text_column(df)

    print("CSV columns:", df.columns.tolist())
    print("Selected column:", text_column)

    if text_column is None:

        return {
            "error": "Could not detect text column automatically"
        }

    print("Sample values:")
    print(df[text_column].head(5).tolist())

    df = df.head(1000)

    results = []
    sentiments = []
    topic_sentiments = []

    for text in df[text_column]:

        text_clean = clean_text(text)

        topic = detect_topic(text)

        inputs = tokenizer(
            text_clean,
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        with torch.no_grad():

            outputs = model(**inputs)

            probs = torch.softmax(
                outputs.logits,
                dim=1
            ).numpy()[0]

        pred_id = int(np.argmax(probs))

        sentiment = labels[pred_id]

        sentiments.append(sentiment)

        topic_sentiments.append((topic, sentiment))

        results.append({
            "tweet": str(text),
            "topic": topic,
            "sentiment": sentiment,
            "confidence": round(float(probs[pred_id]), 3)
        })


    # =============================
    # OVERALL SENTIMENT CHART
    # =============================

    sentiment_order = [
        "Positive 😊",
        "Negative 😡",
        "Neutral 😐"
    ]

    counts = pd.Series(sentiments).value_counts().reindex(
        sentiment_order,
        fill_value=0
    )

    total = counts.sum()

    if total > 0:
        percentages = counts / total * 100
    else:
        percentages = counts

    colors = [
        "#16a34a",
        "#dc2626",
        "#f59e0b"
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        counts.index,
        counts.values,
        color=colors,
        width=0.55
    )

    ax.set_title(
        "Overall Sentiment Distribution",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    ax.set_ylabel(
        "Number of Reviews",
        fontsize=11
    )

    ax.set_ylim(
        0,
        max(counts.max() * 1.2, 1)
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    for i, bar in enumerate(bars):

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(counts.max() * 0.02, 0.1),
            f"{int(height)} ({percentages.iloc[i]:.1f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold"
        )

    plt.tight_layout()

    buf = io.BytesIO()

    plt.savefig(
        buf,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )

    buf.seek(0)

    overall_chart = base64.b64encode(
        buf.read()
    ).decode("utf-8")

    plt.close(fig)


    # =============================
    # TOPIC SENTIMENT CHART
    # =============================

    topic_df = pd.DataFrame(
        topic_sentiments,
        columns=["topic", "sentiment"]
    )

    pivot = pd.crosstab(
        topic_df["topic"],
        topic_df["sentiment"]
    )

    topic_order = [
        "Negative 😡",
        "Neutral 😐",
        "Positive 😊"
    ]

    pivot = pivot.reindex(
        columns=topic_order,
        fill_value=0
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    pivot.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["#dc2626", "#f59e0b", "#16a34a"]
    )

    ax.set_title(
        "Topic-wise Sentiment Analysis",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    ax.set_xlabel("Topics")
    ax.set_ylabel("Number of Reviews")

    ax.legend(title="Sentiment")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    plt.xticks(rotation=35, ha="right")

    plt.tight_layout()

    buf2 = io.BytesIO()

    plt.savefig(
        buf2,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )

    buf2.seek(0)

    topic_chart = base64.b64encode(
        buf2.read()
    ).decode("utf-8")

    plt.close(fig)


    # =============================
    # NEGATIVE ISSUES RANKING CHART
    # =============================

    neg_counts = topic_df[
        topic_df["sentiment"] == "Negative 😡"
    ]["topic"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 5))

    if len(neg_counts) > 0:

        bars = ax.bar(
            neg_counts.index,
            neg_counts.values,
            color="#dc2626"
        )

        ax.set_title(
            "Top Negative Issues",
            fontsize=16,
            fontweight="bold",
            pad=20
        )

        ax.set_ylabel("Number of Complaints")

        for bar in bars:

            height = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                str(int(height)),
                ha="center",
                va="bottom",
                fontweight="bold"
            )

        plt.xticks(rotation=35, ha="right")

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        ax.set_axisbelow(True)

    else:

        ax.text(
            0.5,
            0.5,
            "No Negative Issues 🎉",
            ha="center",
            va="center"
        )

        ax.set_title("Top Negative Issues")

    plt.tight_layout()

    buf3 = io.BytesIO()

    plt.savefig(
        buf3,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )

    buf3.seek(0)

    negative_chart = base64.b64encode(
        buf3.read()
    ).decode("utf-8")

    plt.close(fig)


    # =============================
    # AI RECOMMENDATIONS
    # =============================

    print("\n===== TOPIC SENTIMENT COUNTS =====")

    print(
        topic_df.groupby(
            ["topic", "sentiment"]
        ).size().unstack(fill_value=0)
    )

    print("\n===== NEGATIVE TOPICS =====")

    print(
        topic_df[
            topic_df["sentiment"] == "Negative 😡"
        ]["topic"].value_counts()
    )

    recommendations = []

    total_topics = topic_df.groupby("topic").size()

    negative_topics = topic_df[
        topic_df["sentiment"] == "Negative 😡"
    ].groupby("topic").size()

    for topic, negative_count in negative_topics.items():

        total_count = total_topics[topic]

        negative_percentage = round(
            (negative_count / total_count) * 100,
            2
        )

        if negative_percentage >= 50:

            priority = "High"

        elif negative_percentage >= 30:

            priority = "Medium"

        else:

            priority = "Low"


        if topic == "Pricing":

            suggestion = "Consider discounts and review pricing strategies."

        elif topic == "Delivery":

            suggestion = "Improve shipping processes and delivery tracking."

        elif topic == "Product Quality":

            suggestion = "Improve product quality checks and inspection."

        elif topic == "Customer Service":

            suggestion = "Improve customer support response time."

        elif topic == "Technical/App Issues":

            suggestion = "Fix technical bugs and improve app reliability."

        else:

            suggestion = f"Investigate customer complaints about {topic}."


        recommendations.append({
            "topic": topic,
            "negative_reviews": int(negative_count),
            "total_reviews": int(total_count),
            "negative_percentage": float(negative_percentage),
            "suggestion": suggestion,
            "priority": priority
        })


    recommendations.sort(
        key=lambda x: x["negative_percentage"],
        reverse=True
    )

    if not recommendations:

        recommendations.append({
            "topic": "Overall",
            "negative_reviews": 0,
            "total_reviews": len(topic_df),
            "negative_percentage": 0,
            "suggestion": "No negative feedback detected.",
            "priority": "Low"
        })


    print("\n===== FINAL RECOMMENDATIONS =====")

    print(recommendations)


    # =============================
    # FINAL RESPONSE
    # =============================

    return {
        "detected_column": text_column,
        "results": results,
        "overall_sentiment_chart": overall_chart,
        "topic_sentiment_chart": topic_chart,
        "negative_topics_chart": negative_chart,
        "recommendations": recommendations
    }


# =============================
# MANUAL CSV UPLOAD
# =============================

@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...)):

    df = pd.read_csv(file.file)

    return analyze_dataframe(df)


# =============================
# CSV LINK SUPPORT
# =============================

@app.post("/predict-csv-link")
async def predict_csv_link(data: dict = Body(...)):

    url = data.get("url")

    if not url:

        return {
            "error": "CSV URL not provided"
        }

    try:

        response = requests.get(url, timeout=30)

        if response.status_code != 200:

            return {
                "error": "Could not download CSV"
            }

        df = pd.read_csv(
            StringIO(response.text)
        )

    except Exception as e:

        return {
            "error": f"Failed to read CSV: {str(e)}"
        }

    return analyze_dataframe(df)


# =============================
# MANUAL TWEET SENTIMENT ANALYSIS
# =============================

@app.post("/predict-text")
async def predict_text(data: dict = Body(...)):

    tweet = data.get("tweet", "")

    if not isinstance(tweet, str) or not tweet.strip():
        return {"error": "Please enter a tweet."}

    text_clean = clean_text(tweet)

    if not text_clean:
        return {"error": "Please enter valid text."}

    inputs = tokenizer(
        text_clean,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probs = torch.softmax(
            outputs.logits,
            dim=1
        ).numpy()[0]

    pred_id = int(np.argmax(probs))

    return {
        "tweet": tweet,
        "topic": detect_topic(tweet),
        "sentiment": labels[pred_id],
        "confidence": round(float(probs[pred_id]) * 100, 2)
    }

