"""OPD waiting-time dashboard. Run: streamlit run app.py (needs opd_data.csv)."""
import sqlite3
from collections import deque

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

FEATURES = ["hour", "minute", "weekday", "queue_length", "in_service", "staff_available"]
TEAL, ORANGE = "#0F766E", "#D97706"

st.set_page_config(page_title="OPD Waiting Times", page_icon="🏥", layout="wide")
st.markdown("""<style>
.stApp {background:#F4F9F9; color:#14343B;}
[data-testid="stSidebar"] {background:#DCEDEB;}
h1, h2, h3 {color:#0B4F4A !important; font-family:Georgia, serif;}
.hero {background:#0B4F4A; border-radius:14px; padding:24px 28px; margin-bottom:18px;}
.hero h1 {color:white !important; margin:0; padding:0;}
.hero p {color:#CDE8E5; margin:8px 0 0;}
[data-testid="stMetric"] {background:white; border:1px solid #CFE3E1;
    border-left:5px solid #0F766E; border-radius:10px; padding:14px 18px;}
.stButton button, .stDownloadButton button {background:#0F766E; border-radius:8px;}
.stButton button p, .stDownloadButton button p {color:white;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load():
    df = pd.read_csv("opd_data.csv", parse_dates=["arrival_time"])
    t = df.arrival_time.dt
    df["date"], df["hour"], df["minute"], df["weekday"] = t.date, t.hour, t.minute, t.dayofweek
    return df


@st.cache_resource
def train(df):
    days = sorted(df.date.unique())
    cut = days[int(len(days) * 0.8)]  # test on the latest 20% of days
    tr, te = df[df.date < cut], df[df.date >= cut]
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=10, random_state=42)
    model.fit(tr[FEATURES], tr.waiting_time_min)
    base = te.hour.map(tr.groupby("hour").waiting_time_min.mean())
    preds = {"Hourly average": base, "Random Forest": model.predict(te[FEATURES])}
    scores = pd.DataFrame({
        name: {"MAE": mean_absolute_error(te.waiting_time_min, p),
               "RMSE": root_mean_squared_error(te.waiting_time_min, p)}
        for name, p in preds.items()}).T.round(2)
    return model, scores


def replay(day, extra_am, extra_pm):
    """Same patients and consultation times, different staffing."""
    arrive = ((day.hour - 9) * 60 + day.minute).tolist()
    service = day.service_time_min.tolist()
    absent = 4 - day.staff_available.iloc[0]
    queue, busy, waits, i, now = deque(), [], [0] * len(arrive), 0, 0
    while i < len(arrive) or queue:
        staff = (4 + extra_am if now < 240 else 3 + extra_pm) - absent
        busy = [end for end in busy if end > now]
        while i < len(arrive) and arrive[i] <= now:
            queue.append(i)
            i += 1
        while queue and len(busy) < staff:
            p = queue.popleft()
            waits[p] = now - arrive[p]
            busy.append(now + service[p])
        now += 1
    return waits


@st.cache_data
def simulate(df, am, pm):
    rows = pd.concat([d[["hour"]].assign(wait=replay(d, am, pm))
                      for _, d in df.groupby("date")])
    return {"Average": rows.wait.mean(), "Longest": rows.wait.max(),
            "Morning avg": rows[rows.hour < 13].wait.mean(),
            "Afternoon avg": rows[rows.hour >= 13].wait.mean()}


@st.cache_data
def scenarios(df):
    plans = {"Current": (0, 0), "Add 1 staff in morning": (1, 0),
             "Add 1 staff in afternoon": (0, 1), "Move 1 staff from afternoon to morning": (1, -1)}
    return pd.DataFrame({n: simulate(df, *p) for n, p in plans.items()}).T.round(1)


df = load()
model, scores = train(df)
result = scenarios(df)
hourly = df.groupby("hour").waiting_time_min.mean().round(1)
best = result.Average.idxmin()

st.markdown("""<div class="hero"><h1>OPD waiting-time dashboard</h1>
<p>See when patients wait longest and test staffing changes.
Synthetic data, decision support only, not for medical priority.</p></div>""",
            unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
c1.metric("Current average wait", f"{result.Average['Current']} min")
c2.metric(f"Best plan: {best}", f"{result.Average[best]} min")
c3.metric("Average prediction error", f"{scores.MAE['Random Forest']} min")

with st.sidebar:
    st.header("AI settings")
    key = st.text_input("Groq API key", type="password",
                        help="Used for this session and not saved.")

overview, predict, staffing, advisor = st.tabs(
    ["Overview", "Predict a wait", "Staffing", "AI recommendation"])

with overview:
    st.subheader("Average wait by hour")
    chart_data = hourly.reset_index()
    chart_data["Hour"] = chart_data.hour.astype(str) + ":00"
    chart = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Hour:N", sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("waiting_time_min:Q", title="Minutes"),
        color=alt.condition(alt.datum.waiting_time_min > 20,
                            alt.value(ORANGE), alt.value(TEAL)),
        tooltip=["Hour", "waiting_time_min"]).properties(height=320)
    st.altair_chart(chart)
    busy_hours = ", ".join(f"{h}:00" for h in hourly[hourly > 20].index)
    if busy_hours:
        st.warning("Average wait is over 20 minutes at " + busy_hours)

with predict:
    left, right = st.columns([2, 1])
    with left:
        hour = st.slider("Arrival hour", 9, 16, 11)
        waiting = st.slider("Patients waiting", 0, 40, 8)
        staff = st.slider("Staff available", 2, 4, 4)
    x = pd.DataFrame([[hour, 30, 0, waiting, staff, staff]], columns=FEATURES)
    right.metric("Estimated wait", f"{model.predict(x)[0]:.0f} min")
    right.caption("Assumes a Monday with all staff busy.")
    with st.expander("How accurate is the model?"):
        st.dataframe(scores)
        st.caption("Errors are in minutes. Lower is better.")

with staffing:
    st.subheader("Compare plans")
    st.dataframe(result)
    st.info(f"Lowest average wait: {best}. Check both shifts and cost before acting.")
    st.subheader("Try your own plan")
    a, b = st.columns(2)
    am = a.slider("Extra morning staff", 0, 2, 0)
    pm = b.slider("Extra afternoon staff", 0, 2, 0)
    mine = simulate(df, am, pm)
    a.metric("Average wait", f"{mine['Average']:.1f} min",
             f"{mine['Average'] - result.Average['Current']:+.1f} min",
             delta_color="inverse")
    b.metric("Longest wait", f"{mine['Longest']:.0f} min")

with advisor:
    if st.button("Get recommendation"):
        if not key:
            st.info("Enter your Gemini API key in the sidebar first.")
        else:
            try:
                from agent import run_agent
                tools = {
                    "get_crowding": ("Average wait by hour", hourly.to_json),
                    "get_accuracy": ("Model and baseline errors", scores.to_json),
                    "get_scenarios": ("Waits for each staffing plan", result.to_json),
                }
                with st.spinner("Reading the results..."):
                    st.session_state.draft = run_agent(key.strip(), tools)
            except Exception as error:
                st.error(f"Recommendation failed: {error}")

    if "draft" in st.session_state:
        text, used = st.session_state.draft
        with st.container(border=True):
            st.write(text)
        choice = st.radio("Your decision", ["Approve", "Reject"],
                          index=None, horizontal=True)
        if st.button("Save decision"):
            if choice:
                with sqlite3.connect("decisions.db") as db:
                    db.execute("CREATE TABLE IF NOT EXISTS decisions (choice TEXT, text TEXT)")
                    db.execute("INSERT INTO decisions VALUES (?, ?)", (choice, text))
                st.success("Decision saved.")
            else:
                st.info("Choose Approve or Reject first.")

    with st.expander("Decision history"):
        with sqlite3.connect("decisions.db") as db:
            db.execute("CREATE TABLE IF NOT EXISTS decisions (choice TEXT, text TEXT)")
            history = pd.read_sql("SELECT choice, text FROM decisions", db)
        if history.empty:
            st.write("No decisions saved yet.")
        else:
            st.dataframe(history)
            st.download_button("Download history", history.to_csv(index=False),
                               "decisions.csv", "text/csv")
