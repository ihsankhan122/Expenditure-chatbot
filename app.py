import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from groq import Groq
import os

# ----------------------------
# CONFIGURATION
# ----------------------------
os.environ["GROQ_API_KEY"] = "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"
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

st.set_page_config(page_title="AI Expense Analyzer", layout="wide")

# ----------------------------
# INITIALIZE SESSION STATE
# ----------------------------
if "expenses" not in st.session_state:
    st.session_state.expenses = pd.DataFrame(columns=["Item", "Category", "Amount", "Date"])

# ----------------------------
# APP HEADER
# ----------------------------
st.title("💰 AI Expense Analyzer")
st.markdown("Track your expenses, visualize trends, and get **AI-powered insights** using **Groq LLM**.")

# ----------------------------
# INPUT SECTION
# ----------------------------
st.subheader("➕ Add New Expense")

with st.form("expense_form"):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        item = st.text_input("Expense Item", placeholder="e.g. Cake, Lunch, Bus Fare")
    with col2:
        category = st.selectbox("Category", ["Food", "Travel", "Shopping", "Bills", "Entertainment", "Health", "Other"])
    with col3:
        amount = st.number_input("Amount (PKR)", min_value=0.0, format="%.2f")
    with col4:
        date = st.date_input("Date")

    submitted = st.form_submit_button("Add Expense")

    if submitted:
        if item and amount > 0:
            new_expense = pd.DataFrame([[item, category, amount, date]], columns=["Item", "Category", "Amount", "Date"])
            st.session_state.expenses = pd.concat([st.session_state.expenses, new_expense], ignore_index=True)
            st.success(f"✅ '{item}' added successfully under {category} category!")
        else:
            st.warning("⚠️ Please enter valid expense details.")

# ----------------------------
# DISPLAY EXPENSE DATA
# ----------------------------
if not st.session_state.expenses.empty:
    st.subheader("📊 Expense Records")
    st.dataframe(st.session_state.expenses, use_container_width=True)

    total_spent = st.session_state.expenses["Amount"].sum()
    st.metric("💵 Total Spent", f"PKR {total_spent:,.2f}")

    # ----------------------------
    # VISUALIZATIONS
    # ----------------------------
    st.subheader("📈 Expense Visualizations")

    col1, col2 = st.columns(2)

    # Spending by Category
    with col1:
        st.markdown("**Spending by Category**")
        fig, ax = plt.subplots()
        st.session_state.expenses.groupby("Category")["Amount"].sum().plot(kind="bar", ax=ax, color="skyblue")
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Total Amount (PKR)")
        st.pyplot(fig)

    # Pie Chart for Category Distribution
    with col2:
        st.markdown("**Expense Category Distribution**")
        fig2, ax2 = plt.subplots()
        st.session_state.expenses.groupby("Category")["Amount"].sum().plot(
            kind="pie", autopct="%1.1f%%", ax=ax2, startangle=90, cmap="Set3"
        )
        ax2.set_ylabel("")
        st.pyplot(fig2)

    # Trend Over Time
    st.markdown("### 📆 Spending Trend Over Time")
    fig3, ax3 = plt.subplots()
    daily_expense = st.session_state.expenses.groupby("Date")["Amount"].sum()
    daily_expense.plot(kind="line", marker="o", ax=ax3, color="orange")
    plt.xticks(rotation=45)
    plt.xlabel("Date")
    plt.ylabel("Amount Spent (PKR)")
    plt.title("Daily Spending Trend")
    st.pyplot(fig3)

    # ----------------------------
    # MONTHLY SUMMARY
    # ----------------------------
    st.subheader("🗓️ Monthly Summary")

    df = st.session_state.expenses.copy()
    df["Month"] = pd.to_datetime(df["Date"]).dt.to_period("M")

    monthly_summary = df.groupby("Month")["Amount"].sum().reset_index()
    monthly_summary["Month"] = monthly_summary["Month"].astype(str)

    fig4, ax4 = plt.subplots()
    ax4.bar(monthly_summary["Month"], monthly_summary["Amount"], color="purple")
    plt.xticks(rotation=45)
    plt.ylabel("Total Amount (PKR)")
    plt.xlabel("Month")
    plt.title("Monthly Spending Overview")
    st.pyplot(fig4)

    # Highlight highest spending month
    highest_month = monthly_summary.loc[monthly_summary["Amount"].idxmax()]
    st.success(f"📅 Highest Spending Month: **{highest_month['Month']}** → **PKR {highest_month['Amount']:.2f}**")

    # ----------------------------
    # AI INSIGHTS (Groq)
    # ----------------------------
    st.subheader("🤖 AI Expense Insights")

    if st.button("Generate AI Spending Insights"):
        with st.spinner("Analyzing your spending patterns..."):
            expense_summary = st.session_state.expenses.to_string(index=False)

            prompt = f"""
            You are a smart financial assistant. Analyze this expense data:
            {expense_summary}

            Please:
            1. Identify my spending habits and top categories.
            2. Highlight any unusual patterns.
            3. Suggest monthly saving strategies.
            4. Give short actionable tips to manage finances better.
            """

            try:
                response = client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama-3.3-70b-versatile",
                )
                ai_message = response.choices[0].message.content
                st.success("✅ AI Insights Generated Successfully!")
                st.markdown(f"**💡 Spending Analysis:**\n\n{ai_message}")

            except Exception as e:
                st.error(f"Error generating insights: {e}")

else:
    st.info("💡 Start by adding some expenses above to view insights and charts.")

# ----------------------------
# FOOTER
# ----------------------------
st.markdown("---")
st.caption("🚀 Powered by Groq LLM & Streamlit | Developed by **Ihsan Mehmood**")
