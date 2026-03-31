from flask import Flask, render_template, request, jsonify, send_file
from transformers import pipeline
from flask_sqlalchemy import SQLAlchemy
import csv
import io

app = Flask(__name__)

# Database config
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///sentiment.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Load AI model
sentiment_pipeline = pipeline("sentiment-analysis")

# Database model
class Sentiment(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    text = db.Column(db.Text)
    label = db.Column(db.String(10))
    score = db.Column(db.Float)

# Create DB
with app.app_context():
    db.create_all()


# ----------------------
# Routes
# ----------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    text = data.get("text")

    result = sentiment_pipeline(text)[0]

    # Save to DB
    entry = Sentiment(
        text=text,
        label=result["label"],
        score=result["score"]
    )
    db.session.add(entry)
    db.session.commit()

    return jsonify({
        "label": result["label"],
        "score": round(result["score"], 2)
    })


@app.route("/history")
def history():
    records = Sentiment.query.all()
    return render_template("history.html", records=records)


@app.route("/download")
def download():
    records = Sentiment.query.all()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["Text", "Sentiment", "Score"])

    for r in records:
        writer.writerow([r.text, r.label, r.score])

    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name="sentiment_history.csv"
    )


# ----------------------
# Run App
# ----------------------
if __name__ == "__main__":
    app.run(debug=True)