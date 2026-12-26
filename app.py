from pathlib import Path

import pandas as pd
import plotly.express as px
from flask import Flask, redirect, render_template_string, request, url_for
from sklearn.cluster import KMeans


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

app = Flask(__name__)
customers = pd.read_csv(DATA_PATH)
model = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
customers["Cluster"] = model.fit_predict(customers[FEATURES])


def segment_details(cluster):
    centers = pd.DataFrame(model.cluster_centers_, columns=FEATURES)
    center = centers.loc[cluster]
    if center["Spending Score (1-100)"] >= 65:
        if center["Annual Income (k$)"] >= 70:
            return "High-Value Customers", "VIP rewards, premium offers and exclusive products"
        return "Young + High Spending", "Youth discounts, fashion offers and social-media promotions"
    if center["Annual Income (k$)"] >= 70:
        return "High Income + Low Spending", "Personalized discounts, targeted campaigns and premium trial offers"
    if center["Annual Income (k$)"] <= 40:
        return "Low Income + Low Spending", "Discounts, basic promotions and budget offers"
    return "Average Customers", "Loyalty points, regular promotions and membership rewards"


def grouped_chart():
    chart = px.scatter(
        customers,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="Cluster",
        hover_data=["Age", "Gender"],
        color_continuous_scale="Turbo",
        title="K-means customer groups",
    )
    chart.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=55, b=20))
    return chart.to_html(full_html=False, include_plotlyjs="cdn")


PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SmartMall | Customer intelligence</title>
  <style>
    :root { --ink:#17231f; --muted:#66736e; --paper:#f6f7f2; --lime:#d6ef68; --line:#dce3dc; --card:#fff; }
    * { box-sizing:border-box; } body { margin:0; background:var(--paper); color:var(--ink); font-family:Georgia, 'Times New Roman', serif; }
    nav { display:flex; justify-content:space-between; align-items:center; padding:24px 6vw; border-bottom:1px solid var(--line); }
    .brand { font-size:22px; font-weight:bold; letter-spacing:.02em; } nav a { color:var(--ink); text-decoration:none; margin-left:25px; font-family:Arial,sans-serif; font-size:13px; font-weight:bold; }
    main { max-width:1180px; margin:0 auto; padding:65px 6vw 90px; } .eyebrow { color:#687c30; text-transform:uppercase; font:700 11px Arial,sans-serif; letter-spacing:.16em; }
    h1 { max-width:700px; font-size:clamp(42px,6vw,76px); line-height:.98; margin:15px 0 22px; font-weight:500; } h2 { font-size:30px; margin:0 0 10px; font-weight:500; }
    p { color:var(--muted); font:16px/1.55 Arial,sans-serif; } .lead { max-width:570px; } .button { display:inline-block; background:var(--ink); color:#fff; padding:15px 20px; margin-top:18px; text-decoration:none; font:700 13px Arial,sans-serif; }
    .stats { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin:55px 0 35px; } .stat, .panel { background:var(--card); border:1px solid var(--line); padding:25px; } .stat strong { display:block; font-size:34px; font-weight:500; } .stat span { color:var(--muted); font:12px Arial,sans-serif; }
    .panel { padding:25px; } .panel-header { display:flex; justify-content:space-between; align-items:end; margin-bottom:15px; } .panel-header p { margin:0; font-size:13px; }
    form { max-width:680px; margin-top:30px; } .fields { display:grid; grid-template-columns:1fr 1fr; gap:18px; } label { font:700 12px Arial,sans-serif; } input, select { display:block; width:100%; margin-top:7px; padding:13px; border:1px solid #cbd5cd; background:#fff; color:var(--ink); font:15px Arial,sans-serif; } .full { grid-column:1/-1; }
    .result { margin-top:38px; display:grid; grid-template-columns:1fr 1fr; gap:16px; } .result .highlight { background:var(--lime); } .result h2 { margin-top:8px; } .result p { color:var(--ink); }
    @media(max-width:650px) { nav { padding:20px; } nav div:last-child { display:none; } main { padding:45px 20px; } .stats, .result, .fields { grid-template-columns:1fr; } .full { grid-column:auto; } }
  </style>
</head>
<body><nav><a class="brand" href="{{ url_for('dashboard') }}">SmartMall Customer Segmentation</a><div><a href="{{ url_for('dashboard') }}">Dashboard</a><a href="{{ url_for('analysis') }}">Customer Analysis</a></div></nav>
<main>{{ content|safe }}</main></body></html>
"""


@app.route("/")
def dashboard():
    content = render_template_string("""
      <div class="eyebrow">Customer intelligence dashboard</div><h1>Know who is ready to buy.</h1>
      <p class="lead">SmartMall turns shopping patterns into useful customer segments and practical offers, powered by K-means clustering.</p>
      <a class="button" href="{{ url_for('analysis') }}">Open customer analysis</a>
      <div class="stats"><div class="stat"><strong>{{ total }}</strong><span>customers analyzed</span></div><div class="stat"><strong>{{ clusters }}</strong><span>customer segments</span></div><div class="stat"><strong>K-means</strong><span>clustering model</span></div></div>
      <section class="panel"><div class="panel-header"><div><div class="eyebrow">Model evaluation</div><h2>How the model grouped the data</h2></div><p>Income vs spending score</p></div>{{ chart|safe }}</section>
    """, total=len(customers), clusters=model.n_clusters, chart=grouped_chart())
    return render_template_string(PAGE, content=content)


@app.route("/analysis", methods=["GET", "POST"])
def analysis():
    result = None
    if request.method == "POST":
        values = pd.DataFrame(
            [[float(request.form[feature]) for feature in FEATURES]],
            columns=FEATURES,
        )
        cluster = int(model.predict(values)[0])
        customer_type, recommendation = segment_details(cluster)
        result = {"cluster": cluster, "type": customer_type, "recommendation": recommendation}
    content = render_template_string("""
      <div class="eyebrow">Customer analysis</div><h1>Find the right offer for one customer.</h1>
      <p class="lead">Enter the customer profile below. The trained model will place it in the closest behavioral segment.</p>
      <form method="post"><div class="fields">
        <div><label for="gender">Gender</label><select id="gender" name="Gender"><option>Female</option><option>Male</option></select></div>
        <div><label for="age">Age</label><input id="age" name="Age" type="number" min="1" max="120" value="30" required></div>
        <div><label for="income">Annual Income (k$)</label><input id="income" name="Annual Income (k$)" type="number" min="1" value="50" required></div>
        <div><label for="score">Spending Score (1-100)</label><input id="score" name="Spending Score (1-100)" type="number" min="1" max="100" value="50" required></div>
      </div><button class="button" type="submit">Classify customer</button></form>
      {% if result %}<div class="result"><div class="panel highlight"><div class="eyebrow">Customer segment</div><h2>{{ result.type }}</h2><p>Assigned to cluster {{ result.cluster }} by K-means.</p></div><div class="panel"><div class="eyebrow">Recommended offers</div><h2>Next best action</h2><p>{{ result.recommendation }}</p></div></div>{% endif %}
    """, result=result)
    return render_template_string(PAGE, content=content)


if __name__ == "__main__":
    app.run(debug=True)