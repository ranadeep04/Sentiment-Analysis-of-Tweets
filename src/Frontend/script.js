
let globalData = null;

// ================= LINK CONVERTER =================
function convertToDirectCSV(url) {

    if (url.includes("drive.google.com")) {
        const match = url.match(/\/d\/(.*?)\//);
        if (match) {
            return `https://drive.google.com/uc?export=download&id=${match[1]}`;
        }
    }

    if (url.includes("github.com")) {
        return url
            .replace("github.com", "raw.githubusercontent.com")
            .replace("/blob/", "/");
    }

    if (url.includes("dropbox.com")) {
        return url.replace("?dl=0", "?dl=1");
    }

    return url;
}


// ================= HTML SAFETY =================
function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}


// ================= SENTIMENT COUNTS =================
function getSentimentCounts() {

    const counts = {
        Positive: 0,
        Negative: 0,
        Neutral: 0
    };

    (globalData?.results || []).forEach(result => {

        const sentiment = String(result.sentiment || "").toLowerCase();

        if (sentiment.includes("positive")) {
            counts.Positive++;
        }
        else if (sentiment.includes("negative")) {
            counts.Negative++;
        }
        else if (sentiment.includes("neutral")) {
            counts.Neutral++;
        }
    });

    return counts;
}


// ================= UPLOAD =================
async function uploadCSV() {

    const fileInput = document.getElementById("csvFile");
    const file = fileInput.files[0];
    const csvLink = document.getElementById("csvLink").value.trim();

    if (!file && !csvLink) {
        alert("Upload CSV or paste CSV link");
        return;
    }

    document.getElementById("loading").style.display = "block";

    try {

        let res;

        if (file) {

            const formData = new FormData();
            formData.append("file", file);

            res = await fetch("http://127.0.0.1:8001/predict-csv", {
                method: "POST",
                body: formData
            });

        } else {

            const directLink = convertToDirectCSV(csvLink);

            res = await fetch("http://127.0.0.1:8001/predict-csv-link", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    url: directLink
                })
            });

        }

        const data = await res.json();

        if (!res.ok || data.error) {
            throw new Error(data.error || "Unable to analyze CSV");
        }

        if (!data.results || !Array.isArray(data.results)) {
            throw new Error("No sentiment results received from backend");
        }

        globalData = data;

        buildTable();
        buildCharts();
        buildReco();

        showHome();
        document.getElementById("tableSection").scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    }
    catch (err) {

        console.error(err);
        alert(err.message || "Failed to fetch CSV");

    }
    finally {

        document.getElementById("loading").style.display = "none";

    }

}


// ================= DASHBOARD + TABLE =================
function buildTable() {

    if (!globalData || !globalData.results) {
        return;
    }

    const counts = getSentimentCounts();
    const total = globalData.results.length;

    const positivePercent = total ? (counts.Positive / total * 100).toFixed(1) : 0;
    const negativePercent = total ? (counts.Negative / total * 100).toFixed(1) : 0;
    const neutralPercent = total ? (counts.Neutral / total * 100).toFixed(1) : 0;

    const html = `
    <div class="dashboard-heading">
        <div>
            <h1>Sentiment Analytics Dashboard</h1>
            <p>Overview of your analyzed reviews and sentiment predictions.</p>
        </div>
    </div>

    <div class="stats-grid">

        <div class="stat-card total-card">
            <div class="stat-icon">📊</div>
            <div class="stat-label">Total Analyzed</div>
            <div class="stat-number">${total}</div>
            <div class="stat-description">Reviews processed</div>
        </div>

        <div class="stat-card positive-card">
            <div class="stat-icon">😊</div>
            <div class="stat-label">Positive</div>
            <div class="stat-number">${counts.Positive}</div>
            <div class="stat-description">${positivePercent}% of total</div>
        </div>

        <div class="stat-card negative-card">
            <div class="stat-icon">😡</div>
            <div class="stat-label">Negative</div>
            <div class="stat-number">${counts.Negative}</div>
            <div class="stat-description">${negativePercent}% of total</div>
        </div>

        <div class="stat-card neutral-card">
            <div class="stat-icon">😐</div>
            <div class="stat-label">Neutral</div>
            <div class="stat-number">${counts.Neutral}</div>
            <div class="stat-description">${neutralPercent}% of total</div>
        </div>

    </div>

    <div class="section-card">

        <h2>📈 Sentiment Distribution</h2>

        <div class="distribution-bar">
            <div class="distribution-positive" style="width:${positivePercent}%"></div>
            <div class="distribution-negative" style="width:${negativePercent}%"></div>
            <div class="distribution-neutral" style="width:${neutralPercent}%"></div>
        </div>

        <div class="distribution-legend">
            <span>🟢 Positive: ${positivePercent}%</span>
            <span>🔴 Negative: ${negativePercent}%</span>
            <span>🟡 Neutral: ${neutralPercent}%</span>
        </div>

    </div>

    <div class="section-card">

        <div class="table-heading">
            <div>
                <h2>📄 Sentiment Results</h2>
                <p>Individual predictions from your uploaded dataset.</p>
            </div>
            <input type="text" id="tableSearch" placeholder="Search reviews..." oninput="filterTable()">
        </div>

        <div class="table-wrapper">
            <table id="resultsTable">

                <thead>
                    <tr>
                        <th>Review / Tweet</th>
                        <th>Topic</th>
                        <th>Sentiment</th>
                        <th>Confidence</th>
                    </tr>
                </thead>

                <tbody>
                    ${globalData.results.map(r => {

        const sentiment = String(r.sentiment || "");
        const lower = sentiment.toLowerCase();

        let sentimentClass = "neutral-badge";

        if (lower.includes("positive")) {
            sentimentClass = "positive-badge";
        }
        else if (lower.includes("negative")) {
            sentimentClass = "negative-badge";
        }

        return `
                        <tr>
                            <td class="review-cell">${escapeHTML(r.tweet)}</td>
                            <td>${escapeHTML(r.topic)}</td>
                            <td>
                                <span class="sentiment-badge ${sentimentClass}">
                                    ${escapeHTML(sentiment)}
                                </span>
                            </td>
                            <td>${escapeHTML(r.confidence)}</td>
                        </tr>
                        `;

    }).join("")}
                </tbody>

            </table>
        </div>

    </div>
    `;

    document.getElementById("tableSection").innerHTML = html;
}


// ================= TABLE SEARCH =================
function filterTable() {

    const search = document.getElementById("tableSearch").value.toLowerCase();

    document.querySelectorAll("#resultsTable tbody tr").forEach(row => {

        row.style.display = row.innerText.toLowerCase().includes(search)
            ? ""
            : "none";

    });

}


// ================= CHARTS =================
function buildCharts() {

    if (!globalData) {
        return;
    }

    const recommendations = globalData.recommendations || [];

    const chartImages = [
        ["📊 Overall Sentiment", globalData.overall_sentiment_chart],
        ["📊 Topic-wise Sentiment", globalData.topic_sentiment_chart],
        ["🚨 Top Negative Issues", globalData.negative_topics_chart],
        ["📊 Model Metrics", globalData.metrics_chart],
        ["🧠 Confusion Matrix", globalData.confusion_matrix_chart]
    ];

    let html = `
    <div class="section-card" id="pdfContent">

        <h1 class="report-title">AI Sentiment Analysis Report</h1>

        <h2>📊 Analysis Summary</h2>

        <p>Total analyzed: ${globalData.results.length}</p>

        <p>Positive: ${getSentimentCounts().Positive}</p>
        <p>Negative: ${getSentimentCounts().Negative}</p>
        <p>Neutral: ${getSentimentCounts().Neutral}</p>
    `;

    chartImages.forEach(([title, chart]) => {

        if (chart) {
            html += `
            <div class="report-chart">
                <h2>${title}</h2>
                <img src="data:image/png;base64,${chart}">
            </div>
            `;
        }

    });

    html += `<h2>🧠 AI Recommendations</h2>`;

    recommendations.forEach(r => {
        html += `
        <div class="recommendation-card">
            <h3>${escapeHTML(r.topic)}</h3>
            <p>Priority: ${escapeHTML(r.priority)}</p>
            <p>Negative Reviews: ${r.negative_reviews}</p>
            <p>Total Reviews: ${r.total_reviews}</p>
            <p>Negative Feedback: ${r.negative_percentage}%</p>
            <p>💡 ${escapeHTML(r.suggestion)}</p>
        </div>
    `;
    });
    html += `
        <h2>📄 Sentiment Results</h2>

        <div class="table-wrapper">
        <table>
            <tr>
                <th>Review / Tweet</th>
                <th>Topic</th>
                <th>Sentiment</th>
                <th>Confidence</th>
            </tr>
    `;

    globalData.results.forEach(r => {

        html += `
        <tr>
            <td>${escapeHTML(r.tweet)}</td>
            <td>${escapeHTML(r.topic)}</td>
            <td>${escapeHTML(r.sentiment)}</td>
            <td>${escapeHTML(r.confidence)}</td>
        </tr>
        `;

    });

    html += `
        </table>
        </div>
    </div>
    `;

    document.getElementById("chartSection").innerHTML = html;
}


// ================= RECOMMENDATIONS =================

function buildReco() {

    const section = document.getElementById("recoSection");

    const recommendations = globalData.recommendations || [];

    if (recommendations.length === 0) {
        section.innerHTML = "<h2>No recommendations available.</h2>";
        return;
    }

    section.innerHTML = `
        <h2>🧠 AI Recommendations</h2>

        <div class="recommendation-container">

            ${recommendations.map(item => {

        if (typeof item === "string") {
            return `
                        <div class="recommendation-card">
                            👉 ${escapeHTML(item)}
                        </div>
                    `;
        }

        return `
                    <div class="recommendation-card">

                        <h3>${escapeHTML(item.topic)}</h3>
                        <span class="priority-badge ${item.priority.toLowerCase()}">
                        ${escapeHTML(item.priority)} Priority
                        </span>

                        <div class="recommendation-stats">
                            <div>
                                <strong>${item.negative_reviews}</strong>
                                <span>Negative Reviews</span>
                            </div>

                            <div>
                                <strong>${item.total_reviews}</strong>
                                <span>Total Reviews</span>
                            </div>

                            <div>
                                <strong>${item.negative_percentage}%</strong>
                                <span>Negative Feedback</span>
                            </div>
                        </div>

                        <p>
                            💡 ${escapeHTML(item.suggestion)}
                        </p>

                    </div>
                `;

    }).join("")}

        </div>
    `;
}


// ================= NAVIGATION =================
function showHome() {

    document.getElementById("chartSection").style.display = "none";
    document.getElementById("recoSection").style.display = "none";
    document.getElementById("tableSection").style.display = "block";

}

function showCharts() {

    if (!globalData) {
        alert("Please upload and analyze a CSV first");
        return;
    }

    document.getElementById("chartSection").style.display = "block";
    document.getElementById("recoSection").style.display = "none";
    document.getElementById("tableSection").style.display = "none";

}

function showReco() {

    if (!globalData) {
        alert("Please upload and analyze a CSV first");
        return;
    }

    document.getElementById("chartSection").style.display = "none";
    document.getElementById("recoSection").style.display = "block";
    document.getElementById("tableSection").style.display = "none";

}


// ================= PDF DOWNLOAD =================
function downloadPDF() {

    const element = document.getElementById("pdfContent");

    if (!element) {
        alert("Upload CSV first");
        return;
    }

    html2pdf().set({
        margin: 10,
        filename: "AI_Sentiment_Report.pdf",
        image: { type: "jpeg", quality: 0.98 },
        html2canvas: { scale: 2 },
        jsPDF: { unit: "mm", format: "a4", orientation: "portrait" }
    }).from(element).save();

}

// ================= MANUAL TWEET ANALYSIS =================

async function analyzeManualTweet() {

    const tweetInput = document.getElementById("manualTweet");
    const resultDiv = document.getElementById("manualResult");
    const loading = document.getElementById("manualLoading");

    const tweet = tweetInput.value.trim();

    if (!tweet) {
        alert("Please enter a tweet.");
        return;
    }

    loading.style.display = "block";
    resultDiv.innerHTML = "";

    try {

        const response = await fetch("http://127.0.0.1:8001/predict-text", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                tweet: tweet
            })
        });

        const data = await response.json();

        if (!response.ok || data.error) {
            throw new Error(data.error || "Prediction failed.");
        }

        const sentiment = data.sentiment.toLowerCase();

        let sentimentClass = "neutral-badge";

        if (sentiment.includes("positive")) {
            sentimentClass = "positive-badge";
        }
        else if (sentiment.includes("negative")) {
            sentimentClass = "negative-badge";
        }

        resultDiv.innerHTML = `
            <div class="manual-result-card">

                <h3>Analysis Result</h3>

                <p><strong>Tweet:</strong></p>
                <p>${escapeHTML(data.tweet)}</p>

                <p>
                    <strong>Topic:</strong>
                    ${escapeHTML(data.topic)}
                </p>

                <p>
                    <strong>Sentiment:</strong>
                    <span class="sentiment-badge ${sentimentClass}">
                        ${escapeHTML(data.sentiment)}
                    </span>
                </p>

                <p>
                    <strong>Confidence:</strong>
                    ${escapeHTML(data.confidence)}%
                </p>

            </div>
        `;

    }
    catch (error) {

        console.error(error);

        resultDiv.innerHTML = `
            <p class="error-message">
                ${escapeHTML(error.message)}
            </p>
        `;

    }
    finally {

        loading.style.display = "none";

    }

}
