from flask import Flask, request, render_template_string
import joblib
import numpy as np
import os

app = Flask(__name__, static_folder="static")

# Muat model jika ada
MODEL_PATH = 'model.pkl'
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    print("Warning: model.pkl tidak ditemukan. Jalankan train_model.py dulu untuk membuat model.")

HTML = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8">
    <title>Titanic Survival Predictor</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
      /* Reset ringan */
      * { box-sizing: border-box; margin: 0; padding: 0; }

      html, body {
        height: 100%;
        font-family: "Poppins", system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial;
        color: #fff;
      }

      body {
        background: url('/static/background.png') no-repeat center center fixed;
        background-size: cover;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 40px;
      }

      /* overlay gelap */
      .overlay {
        position: absolute;
        inset: 0;
        background: rgba(5,10,15,0.45);
        z-index: 0;
        pointer-events: none;
      }

      /* Kontainer utama: dua kolom */
      .wrap {
        position: relative;
        z-index: 1;
        width: min(1200px, 96%);
        height: 80vh;
        display: flex;
        gap: 28px;
        align-items: stretch;
      }

      /* Kiri: hero title */
      .hero {
        flex: 0 0 42%;
        display: flex;
        align-items: center;
        justify-content: flex-start;
        padding-left: 30px;
      }

      .hero-inner {
        max-width: 320px;
      }

      .title {
         font-family: "Times New Roman", serif;
         font-size: 88px;
         line-height: 0.9;
         letter-spacing: 10px;
         margin-bottom: 18px;
         user-select: none;
         display: flex;
         flex-direction: row;
         gap: 8px; /* jarak antar huruf */
      }

        .title span {
           display: inline-block;
            transition: transform 0.22s cubic-bezier(.2,.9,.2,1);
            cursor: default;
        }

        .title span:hover {
         transform: translateY(-9px);
        }


      .subtitle {
        font-size: 18px;
        font-weight: 300;
        opacity: 0.95;
      }

      .hero-gif {
  display: block;
  margin-top: 20px;
  width: 100px;          /* ukuran default gif */
  height: auto;
  opacity: 0.9;
  filter: drop-shadow(0 4px 8px rgba(0,0,0,0.4));
  animation: fadeIn 1.2s ease-in-out;
}

@keyframes fadeIn {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 0.9; transform: translateY(0); }
}


      /* Kanan: card form */
      .card {
        flex: 0 0 58%;
        background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(0,0,0,0.18));
        border-radius: 18px;
        padding: 28px;
        border: 1px solid rgba(255,255,255,0.12);
        box-shadow: 0 12px 30px rgba(2,8,12,0.6);
        overflow: auto;
        backdrop-filter: blur(6px);
      }

      form {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 14px 18px;
        align-items: center;
      }

      label {
        display:block;
        font-size: 13px;
        color: rgba(255,255,255,0.9);
        margin-bottom: 6px;
      }

      /* input & select ukuran presisi */
      input[type="number"], select, input[type="text"] {
        width: 100%;
        height: 44px;
        padding: 8px 12px;
        border-radius: 8px;
        border: 1px solid rgba(255,255,255,0.12);
        background: rgba(255,255,255,0.03);
        color: #fff;
        font-size: 15px;
        outline: none;
        transition: border-color .15s ease, box-shadow .15s ease;
      }
      input:focus, select:focus {
        border-color: rgba(255,255,255,0.26);
        box-shadow: 0 4px 14px rgba(0,0,0,0.45);
      }

      /* field full width */
      .full { grid-column: 1 / -1; }

      /* button full width dan gaya */
      button {
        grid-column: 1 / -1;
        height: 46px;
        border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.16);
        background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.00));
        color: #fff;
        font-weight: 700;
        letter-spacing: 1.6px;
        cursor: pointer;
        transition: transform .08s ease, background .12s ease;
      }
      button:hover { transform: translateY(-2px); background: rgba(255,255,255,0.03); }

      /* hasil prediksi */
      .result {
        margin-top: 18px;
        padding: 18px;
        border-radius: 12px;
        text-align: center;
        font-weight: 600;
      }
      .result .prob { font-weight: 400; margin-top: 6px; font-size: 14px; opacity: 0.95; }

      .survived { background: #0b5f2a; color: #e6f6ea; }
      .not { background: #6f0d0d; color: #fdecec; }

      .icon {
        margin-top: 12px;
        font-size: 48px;
        filter: drop-shadow(0 6px 10px rgba(0,0,0,0.45));
      }

      /* scrollbar card kecil */
      .card::-webkit-scrollbar { height: 6px; width: 6px; }
      .card::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.06); border-radius: 10px; }

      /* responsive */
      @media (max-width: 900px) {
        .wrap { flex-direction: column; height: auto; gap: 18px; padding-bottom: 40px; }
        .hero { justify-content: center; padding-left: 0; }
        .hero-inner { text-align: center; max-width: none; }
        .card { width: 100%; }
        .title { font-size: 56px; letter-spacing: 8px; }
      }

    </style>
  </head>
  <body>
    <div class="overlay"></div>
    <div class="wrap">

      <!-- KIRI: Judul besar -->
      <div class="hero">
        <div class="hero-inner">
          <div class="title">
            {% for ch in "TITANIC" %}
              <span>{{ ch }}</span>
            {% endfor %}
          </div>
          <div class="subtitle">Survival Predictor (Decision Tree)</div>
          <img src="/static/animation.gif" alt="animation" class="hero-gif">
        </div>
      </div>

      <!-- KANAN: Form kartu -->
      <div class="card">
        <form method="post">
          <div>
            <label>Pclass (Tingkat kelas: 1, 2, 3)</label>
            <select name="Pclass"><option>1</option><option>2</option><option selected>3</option></select>
          </div>

          <div>
            <label>SEX</label>
            <select name="Sex"><option value="0">Male</option><option value="1" selected>Female</option></select>
          </div>

          <div>
            <label>Age (tahun)</label>
            <input type="number" name="Age" value="30" step="1" min="0" />
          </div>

          <div>
            <label>SibSp (Jumlah saudara / pasangan di kapal)</label>
            <input type="number" name="SibSp" value="0" min="0" />
          </div>

          <div>
            <label>Parch (Jumlah orang tua/anak di kapal)</label>
            <input type="number" name="Parch" value="0" min="0" />
          </div>

          <div>
            <label>Fare (Harga tiket, contoh: 32.2)</label>
            <input type="number" name="Fare" value="32.2" step="0.1" min="0" />
          </div>

          <div class="full">
            <label>Embarked (Pelabuhan naik)</label>
            <select name="Embarked">
              <option value="S" selected>S (Southampton)</option>
              <option value="C">C (Cherbourg)</option>
              <option value="Q">Q (Queenstown)</option>
            </select>
          </div>

          <button type="submit">PREDICT</button>
        </form>

        {% if result is defined %}
          <div class="result {{ 'survived' if result == 'Survived' else 'not' }}">
            <div><strong>Hasil Prediksi: {{ result }}</strong></div>
            <div class="prob">Probabilitas selamat (perkiraan): {{ proba }}%</div>
            <div class="icon">
              {% if result == 'Survived' %}
                ❤️
              {% else %}
                ☠️
              {% endif %}
            </div>
          </div>
        {% endif %}

      </div>
    </div>
  </body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if model is None:
            return render_template_string(HTML, result="Model belum tersedia.", proba="0.0")
        # Ambil input dari form
        Pclass = int(request.form.get('Pclass', 3))
        Sex = int(request.form.get('Sex', 1))
        Age = float(request.form.get('Age', 30))
        SibSp = int(request.form.get('SibSp', 0))
        Parch = int(request.form.get('Parch', 0))
        Fare = float(request.form.get('Fare', 32.2))
        Embarked = request.form.get('Embarked', 'S')

        # Encode Embarked sesuai preprocessing (Embarked_Q, Embarked_S with drop_first)
        embarked_Q = 1 if Embarked == 'Q' else 0
        embarked_S = 1 if Embarked == 'S' else 0

        x = np.array([[Pclass, Sex, Age, SibSp, Parch, Fare, embarked_Q, embarked_S]])
        pred = model.predict(x)[0]
        proba = model.predict_proba(x)[0][1] * 100  # dalam persen
        result_text = "Survived" if pred == 1 else "Not Survived"
        proba_text = f"{proba:.1f}"
        return render_template_string(HTML, result=result_text, proba=proba_text)

    return render_template_string(HTML)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
