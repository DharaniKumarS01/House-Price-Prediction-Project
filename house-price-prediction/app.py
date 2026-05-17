from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd
import json

app = Flask(__name__)

# 🔹 Load models safely
lr = pickle.load(open("model/lr.pkl", "rb"))
dt = pickle.load(open("model/dt.pkl", "rb"))
rf = pickle.load(open("model/rf.pkl", "rb"))

# 🔹 Load model scores
with open("model/scores.json", "r") as f:
    model_scores = json.load(f)

best_model_name = max(model_scores, key=model_scores.get)

# 🔹 Load dataset once
data = pd.read_csv("dataset.csv")

# 🔹 Location mapping
location_map = {
    'Urban': 0,
    'Suburban': 1,
    'Rural': 2
}
reverse_location = {v: k for k, v in location_map.items()}

# 🔹 Clean dataset
data['location'] = data['location'].map(location_map)
data = data.dropna()


# 🔥 EMI FUNCTION (SAFE VERSION)
def calculate_emi(P, annual_rate, years):
    r = annual_rate / (12 * 100)
    n = years * 12

    if r == 0:  # 🔴 FIX: avoid division error
        return int(P / n)

    emi = (P * r * (1 + r)**n) / ((1 + r)**n - 1)
    return int(emi)


@app.route('/')
def home():
    return render_template('index.html')


# =========================
# 🔹 PRICE PREDICTION MODULE
# =========================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        area = float(request.form.get('area', 0))
        bedrooms = int(request.form.get('bedrooms', 0))
        bathrooms = int(request.form.get('bathrooms', 0))
        age = int(request.form.get('age', 0))
        location = request.form.get('location')

        if not location:
            return render_template('index.html', prediction_text="Please select location")

        loc_value = location_map.get(location)

        if loc_value is None:
            return render_template('index.html', prediction_text="Invalid location selected")

        features = np.array([[area, bedrooms, bathrooms, loc_value, age]])

        # 🔥 MULTI-MODEL PREDICTIONS
        lr_price = max(0, int(lr.predict(features)[0]))
        dt_price = max(0, int(dt.predict(features)[0]))
        rf_price = max(0, int(rf.predict(features)[0]))

        # 🔥 AUTO BEST MODEL
        if best_model_name == "Linear Regression":
            price = lr_price
        elif best_model_name == "Decision Tree":
            price = dt_price
        else:
            price = rf_price

        selected_model = request.form.get("model_choice")

        # 🔥 USER MODEL OVERRIDE
        if selected_model == "Linear Regression":
            price = lr_price
            best_model = "Linear Regression"
        elif selected_model == "Decision Tree":
            price = dt_price
            best_model = "Decision Tree"
        elif selected_model == "Random Forest":
            price = rf_price
            best_model = "Random Forest"
        else:
            best_model = best_model_name

        # =========================
        # 🔥 EMI CALCULATION
        # =========================

        interest = float(request.form.get('interest', 8.5))
        tenure = int(request.form.get('tenure', 20))

        loan_amount = int(price * 0.8)

        emi = calculate_emi(loan_amount, interest, tenure)

        # 🔥 NEW: Total cost
        total_payment = emi * tenure * 12
        total_interest = total_payment - loan_amount

        # 🔥 NEW: Affordability
        recommended_salary = emi * 3

        if recommended_salary < 50000:
            affordability = "✅ Affordable"
        elif recommended_salary < 100000:
            affordability = "⚠️ Slightly Risky"
        else:
            affordability = "❌ Risky"

        # =========================

        # 🔹 Area trend
        area_range = list(range(800, 2600, 100))
        price_trend = []

        for a in area_range:
            pred = rf.predict([[a, bedrooms, bathrooms, loc_value, age]])
            price_trend.append(max(0, int(pred[0])))

        # 🔹 Location comparison
        location_prices = []
        for loc in ['Urban', 'Suburban', 'Rural']:
            val = location_map[loc]
            pred = rf.predict([[area, bedrooms, bathrooms, val, age]])
            location_prices.append(max(0, int(pred[0])))

        # 🔹 Best time to buy
        future_prices = []
        for i in range(1, 6):
            pred = rf.predict([[area, bedrooms, bathrooms, loc_value, age + i]])
            future_prices.append(max(0, int(pred[0])))

        if future_prices[-1] > price:
            buy_advice = "📈 Prices may increase. Buying now is recommended before prices rise."
        elif future_prices[-1] < price:
            buy_advice = "📉 Prices may decrease. You can wait to get a better deal."
        else:
            buy_advice = "⚖️ Prices remain stable. You can buy anytime."

        return render_template(
            'index.html',
            prediction_text=f"Estimated Price: ₹{price}",
            lr_price=lr_price,
            dt_price=dt_price,
            rf_price=rf_price,
            best_model=best_model,
            model_scores=model_scores,
            area_data=area_range,
            price_data=price_trend,
            location_data=location_prices,
            buy_advice=buy_advice,

            # 🔥 EMI + NEW DATA
            emi=emi,
            loan_amount=loan_amount,
            interest=interest,
            tenure=tenure,
            total_payment=total_payment,
            total_interest=total_interest,
            recommended_salary=recommended_salary,
            affordability=affordability,

            budget_results=None,
            budget_result=None
        )

    except Exception as e:
        return f"Error: {str(e)}"


# =========================
# 🔹 BUDGET MODULE
# =========================
@app.route('/budget', methods=['POST'])
def budget():
    try:
        budget = request.form.get('budget')

        if not budget:
            return render_template('index.html', budget_result="Please enter budget")

        budget = int(budget)

        filtered = data[data['price'] <= budget]

        if not filtered.empty:
            filtered = filtered.sort_values(by='price', ascending=False)
            results = filtered.head(6).to_dict(orient='records')

            for r in results:
                r['location'] = reverse_location[int(r['location'])]

                if 'image' not in r or pd.isna(r.get('image')):
                    r['image'] = "https://images.unsplash.com/photo-1568605114967-8130f3a36994"
        else:
            results = []

        return render_template(
            'index.html',
            budget_results=results,
            prediction_text=None,
            buy_advice=None
        )

    except:
        return render_template(
            'index.html',
            budget_result="⚠️ Invalid budget input",
            budget_results=None
        )


if __name__ == "__main__":
    app.run(debug=True)