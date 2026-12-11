
from flask import Flask, request, render_template
from flask_cors import cross_origin
import sklearn
import pickle
import pandas as pd
from datetime import datetime

app = Flask(__name__)

# Load trained model and feature columns
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))


@app.route("/")
@cross_origin()
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
@cross_origin()
def predict():

    if request.method == "POST":

        try:
            # Get input values
            airline = request.form["Airline"]
            source = request.form["Source"]
            destination = request.form["Destination"]
            total_stops = int(request.form["Total_Stops"])

            journey_date = datetime.strptime(
                request.form["Date_of_Journey"], "%Y-%m-%d"
            )

            dep_time = datetime.strptime(
                request.form["Dep_Time"], "%H:%M"
            )

            arrival_time = datetime.strptime(
                request.form["Arrival_Time"], "%H:%M"
            )

            duration_hr = int(request.form["Duration_Hours"])
            duration_min = int(request.form["Duration_Minutes"])

            # Create input dictionary
            input_data = {column: 0 for column in columns}

            input_data["Total_Stops"] = total_stops
            input_data["Journey_Day"] = journey_date.day
            input_data["Journey_Month"] = journey_date.month
            input_data["Dep_Hour"] = dep_time.hour
            input_data["Dep_Minute"] = dep_time.minute
            input_data["Arrival_Hour"] = arrival_time.hour
            input_data["Arrival_Minute"] = arrival_time.minute
            input_data["Duration_Hours"] = duration_hr
            input_data["Duration_Minutes"] = duration_min

            # One Hot Encoding
            airline_column = "Airline_" + airline
            source_column = "Source_" + source
            destination_column = "Destination_" + destination

            if airline_column in input_data:
                input_data[airline_column] = 1

            if source_column in input_data:
                input_data[source_column] = 1

            if destination_column in input_data:
                input_data[destination_column] = 1

            # Convert into DataFrame
            input_df = pd.DataFrame([input_data], columns=columns)

            # Predict flight price
            prediction = model.predict(input_df)[0]

            prediction = round(prediction, 2)

            return render_template(
                "index.html",
                prediction_text=f"Predicted Flight Price: Rs. {prediction}"
            )

        except Exception as e:
            return render_template(
                "index.html",
                prediction_text=f"Error: {str(e)}"
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
