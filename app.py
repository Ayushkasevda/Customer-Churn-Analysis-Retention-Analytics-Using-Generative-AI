import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from google import genai
from google.genai import types

st.set_page_config(page_title="Customer Churn Analytics", page_icon="📊", layout="wide")

@st.cache_data
def load_data():
    path = "customer_churn_cleaned.csv"
    if not os.path.exists(path):
        raise FileNotFoundError("customer_churn_cleaned.csv is missing. Add it to the app repository.")
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip()
    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    numeric_columns = [
        "Age", "TenureMonths", "MonthlyCharges", "MonthlyChargesAfterDiscount",
        "TotalCharges", "DiscountPercent", "LatePaymentsLast12M",
        "BillingIssuesLast12M", "SupportTicketsLast12M", "ComplaintsLast12M",
        "CallCenterCallsLast12M", "NetworkOutageHoursLast12M",
        "AvgResolutionHours", "SatisfactionScore1to5", "NPSScore0to10"
    ]
    for col in numeric_columns:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    if "Churn" in data.columns:
        s = data["Churn"].astype(str).str.strip().str.lower()
        data["_ChurnFlag"] = s.map({
            "yes": 1, "true": 1, "1": 1, "churned": 1,
            "no": 0, "false": 0, "0": 0, "retained": 0, "active": 0
        })
    elif "CustomerStatus" in data.columns:
        s = data["CustomerStatus"].astype(str).str.strip().str.lower()
        data["_ChurnFlag"] = s.map({"churned": 1, "churn": 1, "retained": 0, "active": 0})
    else:
        data["_ChurnFlag"] = np.nan
    return data

try:
    df = load_data()
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.title("📊 Customer Churn Analysis & Retention Analytics")
st.caption("Python • Pandas • Power BI-style dashboard • Gemini AI chatbot")

# Sidebar filters
st.sidebar.header("Dashboard Filters")
filtered = df.copy()
filter_columns = ["State", "ContractType", "PlanType", "CustomerStatus", "TenureGroup"]
for col in filter_columns:
    if col in filtered.columns:
        choices = sorted(filtered[col].dropna().astype(str).unique().tolist())
        selected = st.sidebar.multiselect(col, choices, default=choices, key=f"filter_{col}")
        if selected:
            filtered = filtered[filtered[col].astype(str).isin(selected)]
        else:
            filtered = filtered.iloc[0:0]

churn = filtered["_ChurnFlag"].dropna()
total = len(filtered)
churned = int(churn.sum()) if len(churn) else 0
retained = int((churn == 0).sum()) if len(churn) else 0
churn_rate = float(churn.mean() * 100) if len(churn) else 0
retention_rate = 100 - churn_rate if len(churn) else 0
revenue_col = "MonthlyChargesAfterDiscount" if "MonthlyChargesAfterDiscount" in filtered.columns else "MonthlyCharges"
revenue = pd.to_numeric(filtered[revenue_col], errors="coerce").sum() if revenue_col in filtered.columns else 0

k1,k2,k3,k4,k5,k6 = st.columns(6)
k1.metric("Total Customers", f"{total:,}")
k2.metric("Churned", f"{churned:,}")
k3.metric("Retained", f"{retained:,}")
k4.metric("Churn Rate", f"{churn_rate:.2f}%")
k5.metric("Retention Rate", f"{retention_rate:.2f}%")
k6.metric("Monthly Charges", f"₹{revenue:,.0f}")

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Customer Status")
    if "CustomerStatus" in filtered.columns:
        status_counts = filtered["CustomerStatus"].value_counts().rename_axis("Status").reset_index(name="Customers")
        st.bar_chart(status_counts.set_index("Status"))
    else:
        st.info("CustomerStatus column is unavailable.")
with right:
    st.subheader("Churn by Contract Type")
    if "ContractType" in filtered.columns:
        if len(churn):
            contract_churn = filtered.groupby("ContractType")["_ChurnFlag"].mean().mul(100).round(2)
            st.bar_chart(contract_churn)
        else:
            st.info("No churn records available for the selected filters.")

left, right = st.columns(2)
with left:
    st.subheader("Churn Reasons")
    if "ChurnReason" in filtered.columns:
        reasons = filtered.loc[filtered["_ChurnFlag"] == 1, "ChurnReason"].dropna()
        reasons = reasons[~reasons.astype(str).str.lower().isin(["not applicable", "nan", ""])]
        if len(reasons):
            st.bar_chart(reasons.value_counts().head(10))
        else:
            st.info("No churn reasons available for the selected filters.")
with right:
    st.subheader("Churn by Tenure Group")
    if "TenureGroup" in filtered.columns and len(churn):
        tenure_churn = filtered.groupby("TenureGroup")["_ChurnFlag"].mean().mul(100).round(2)
        st.bar_chart(tenure_churn)
    else:
        st.info("TenureGroup analysis is unavailable.")

left, right = st.columns(2)
with left:
    st.subheader("Customer Satisfaction")
    if "CustomerStatus" in filtered.columns and "SatisfactionScore1to5" in filtered.columns:
        sat = filtered.groupby("CustomerStatus")["SatisfactionScore1to5"].mean().round(2)
        st.bar_chart(sat)
    else:
        st.info("Satisfaction data is unavailable.")
with right:
    st.subheader("Monthly Charges by Customer Status")
    if "CustomerStatus" in filtered.columns and revenue_col in filtered.columns:
        rev = filtered.groupby("CustomerStatus")[revenue_col].sum().round(2)
        st.bar_chart(rev)
    else:
        st.info("Revenue data is unavailable.")

with st.expander("View filtered customer data"):
    st.dataframe(filtered.drop(columns=["_ChurnFlag"], errors="ignore"), use_container_width=True)
    st.download_button(
        "Download filtered data as CSV",
        filtered.drop(columns=["_ChurnFlag"], errors="ignore").to_csv(index=False).encode("utf-8"),
        "filtered_customer_churn.csv",
        "text/csv"
    )

# ---------------- AI CHATBOT ----------------
st.divider()
st.header("🤖 Customer Churn AI Chatbot")
st.write("Ask questions about churn, retention, customer segments, contracts, plans, revenue, feedback and support.")

api_key = None
try:
    api_key = st.secrets.get("GEMINI_API_KEY", None)
except Exception:
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.warning("Gemini API key is not configured. Add GEMINI_API_KEY in Streamlit Community Cloud → App settings → Secrets.")
else:
    client = genai.Client(api_key=api_key)
    model_name = "gemini-flash-lite-latest"

    schema = {
        col: {
            "data_type": str(df[col].dtype),
            "sample_values": [str(x) for x in df[col].dropna().unique()[:8]],
            "missing_values": int(df[col].isna().sum())
        }
        for col in df.columns if col != "_ChurnFlag"
    }

    system_prompt = """
You are an expert Customer Churn Data Analyst. Convert the user's question into ONLY valid JSON.
Use only the real dataset columns provided. Never invent a column.
Operations: summary, metric, group, distribution, rows, missing, correlation, comparison.
JSON shape:
{"operation":"group","column":null,"group_by":"State","metric":"count","second_column":null,
"top_n":10,"sort":"descending","filters":[]}
Metrics: count, sum, mean, median, min, max, churn_rate, retention_rate.
Filters: [{"column":"State","operator":"equals","value":"Rajasthan"}]
Operators: equals, not_equals, contains, greater_than, less_than, greater_equal, less_equal.
Use summary for overall summary; missing for missing values; distribution for category counts;
group for group analysis; rows for customer records; correlation for correlation; comparison for grouped numeric stats.
Churn rate is mean of _ChurnFlag * 100; retention rate is 100 minus churn rate.
For revenue, choose MonthlyChargesAfterDiscount if available, otherwise MonthlyCharges.
Do not return SQL or Python. If a request cannot be mapped, return {"operation":"unsupported"}.
"""
    def apply_filters(data, filters):
        result = data.copy()
        for f in filters or []:
            col, op, value = f.get("column"), f.get("operator"), f.get("value")
            if col not in result.columns:
                raise ValueError(f"Column not found: {col}")
            series = result[col]
            if op == "equals":
                result = result[series.astype(str).str.lower() == str(value).lower()]
            elif op == "not_equals":
                result = result[series.astype(str).str.lower() != str(value).lower()]
            elif op == "contains":
                result = result[series.astype(str).str.contains(str(value), case=False, na=False)]
            else:
                numeric = pd.to_numeric(series, errors="coerce")
                val = float(value)
                if op == "greater_than": result = result[numeric > val]
                elif op == "less_than": result = result[numeric < val]
                elif op == "greater_equal": result = result[numeric >= val]
                elif op == "less_equal": result = result[numeric <= val]
                else: raise ValueError(f"Unsupported filter operator: {op}")
        return result

    def execute_plan(plan):
        operation = plan.get("operation")
        column = plan.get("column")
        group_by = plan.get("group_by")
        metric = plan.get("metric", "count")
        top_n = max(1, min(int(plan.get("top_n") or 10), 100))
        data = apply_filters(df, plan.get("filters", []))
        sort_ascending = plan.get("sort", "descending") == "ascending"

        if operation == "summary":
            c = data["_ChurnFlag"].dropna()
            return {"total_customers": len(data), "churned_customers": int(c.sum()),
                    "retained_customers": int((c == 0).sum()),
                    "churn_rate_percent": round(float(c.mean()*100),2) if len(c) else None,
                    "retention_rate_percent": round(float((1-c.mean())*100),2) if len(c) else None}
        if operation == "missing":
            missing = data.isna().sum()
            return {"missing_values": missing[missing > 0].to_dict(),
                    "total_missing": int(missing.sum())}
        if operation == "metric":
            if metric == "count": return {"result": len(data)}
            if metric in ("churn_rate", "retention_rate"):
                c = data["_ChurnFlag"].dropna()
                if not len(c): return {"error":"Churn information unavailable"}
                rate = c.mean()*100
                if metric == "retention_rate": rate = 100-rate
                return {"result_percent":round(float(rate),2),"customer_count":len(c)}
            if column not in data.columns: return {"error":"Requested column not found"}
            s = pd.to_numeric(data[column], errors="coerce")
            funcs = {"sum":s.sum,"mean":s.mean,"median":s.median,"min":s.min,"max":s.max,"count":s.count}
            if metric not in funcs: return {"error":"Unsupported metric"}
            val = funcs[metric]()
            return {"column":column,"metric":metric,"result":round(float(val),2) if pd.notna(val) else None}
        if operation == "group":
            if group_by not in data.columns: return {"error":"Grouping column not found"}
            if metric == "count": result = data.groupby(group_by, dropna=False).size()
            elif metric in ("churn_rate","retention_rate"):
                result = data.groupby(group_by)["_ChurnFlag"].mean()*100
                if metric == "retention_rate": result = 100-result
            else:
                if column not in data.columns: return {"error":"Metric column not found"}
                result = data.groupby(group_by)[column].agg(metric)
            result = result.sort_values(ascending=sort_ascending).head(top_n)
            return result.round(2).to_dict()
        if operation == "distribution":
            if column not in data.columns: return {"error":"Column not found"}
            return data[column].value_counts(dropna=False).head(top_n).to_dict()
        if operation == "rows":
            return data.drop(columns=["_ChurnFlag"], errors="ignore").head(top_n).to_dict(orient="records")
        if operation == "correlation":
            second = plan.get("second_column")
            if column not in data.columns or second not in data.columns: return {"error":"Correlation columns unavailable"}
            val = data[[column,second]].corr().iloc[0,1]
            return {"correlation":round(float(val),3) if pd.notna(val) else None}
        if operation == "comparison":
            if group_by not in data.columns or column not in data.columns: return {"error":"Comparison columns unavailable"}
            return data.groupby(group_by)[column].agg(["count","mean","min","max"]).round(2).to_dict()
        return {"error":"Could not map the question to an available analysis."}

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    question = st.chat_input("Ask about your customer data...")
    if question:
        st.session_state.chat_history.append({"role":"user","content":question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Analysing the dataset..."):
                try:
                    plan_prompt = f"{system_prompt}\nDATASET SCHEMA:\n{json.dumps(schema)}\nUSER QUESTION:\n{question}\nReturn JSON only."
                    plan_response = client.models.generate_content(
                        model=model_name, contents=plan_prompt,
                        config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0)
                    )
                    plan = json.loads(plan_response.text)
                    result = execute_plan(plan)
                    answer_prompt = f"""
USER QUESTION: {question}
ACTUAL PYTHON ANALYSIS RESULT: {json.dumps(result, default=str)}
Answer in clear simple English. Use only this result; do not invent numbers.
If data is unavailable, say so. Give a useful business insight when appropriate.
Do not claim predictive machine learning was used.
"""
                    answer_response = client.models.generate_content(model=model_name, contents=answer_prompt)
                    answer = answer_response.text or "I couldn't generate an answer."
                except Exception as exc:
                    answer = f"Unable to process this question: {exc}"
                st.markdown(answer)
        st.session_state.chat_history.append({"role":"assistant","content":answer})
