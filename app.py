# app.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# Load model
model = joblib.load("model.pkl")

st.title("Student Marks Predictor")

# Student info
student_name = st.text_input("Student Name")
student_id = st.text_input("Student ID")

# Input first and second term marks
g1 = st.number_input("First Term Marks (out of 100)", min_value=0.0, max_value=100.0)
g2 = st.number_input("Second Term Marks (out of 100)", min_value=0.0, max_value=100.0)
studytime = st.number_input("Daily Study Time (hours)", min_value=0.0)
absences = st.number_input("Absence Percentage", min_value=0.0, max_value=100.0)

if st.button("Predict Final Term Marks"):
    X_new = pd.DataFrame([[g1, g2, studytime, absences]], columns=["G1", "G2", "studytime", "absences"])
    prediction = model.predict(X_new)[0]
    st.success(f"Predicted Final Marks: {prediction:.2f}")

    # Plot chart
    labels = ["First Term", "Second Term", "Prediction"]
    values = [g1, g2, prediction]

    fig, ax = plt.subplots()
    bars = ax.bar(labels, values, width=0.3, color='green')
    ax.set_ylim(0, 100)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, yval + 1, f"{yval:.2f}", ha='center', va='bottom')
    st.pyplot(fig)

    # Generate PDF
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    # Draw border
    c.rect(20, 20, width - 40, height - 40)

    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, height - 50, f"Student Marks Report")
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"Name: {student_name}")
    c.drawString(50, height - 100, f"ID: {student_id}")

    # Table
    table_data = [["Term", "Marks"],
                  ["First Term", f"{g1:.2f}"],
                  ["Second Term", f"{g2:.2f}"],
                  ["Predicted Final", f"{prediction:.2f}"]]

    y_table = height - 150
    for row in table_data:
        c.drawString(50, y_table, row[0])
        c.drawString(200, y_table, row[1])
        y_table -= 20

    # Save chart as image
    fig.savefig("chart.png")
    c.drawImage("chart.png", 50, y_table - 220, width=500, height=200)

    c.showPage()
    c.save()
    buffer.seek(0)

    st.download_button("Download PDF", buffer, file_name="student_report.pdf", mime="application/pdf")
