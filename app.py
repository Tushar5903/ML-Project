
from flask import Flask, request, render_template

from scr.pipeline.predict_pipeline import (
    CustomData,
    PredictPipeline
)

application = Flask(__name__)
app = application


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict_datapoint():

    if request.method == 'POST':

        # Store submitted values
        form_data = request.form.to_dict()

        try:
            data = CustomData(
                gender=form_data.get('gender'),
                race_ethnicity=form_data.get('race_ethnicity'),
                parental_level_of_education=form_data.get(
                    'parental_level_of_education'
                ),
                lunch=form_data.get('lunch'),
                test_preparation_course=form_data.get(
                    'test_preparation_course'
                ),
                reading_score=int(form_data.get('reading_score')),
                writing_score=int(form_data.get('writing_score'))
            )

            # Convert input into DataFrame
            pred_df = data.get_data_as_dataframe()

            print("Input DataFrame:")
            print(pred_df)

            # Generate prediction
            predict_pipeline = PredictPipeline()
            results = predict_pipeline.predict(pred_df)

            print("Prediction Result:", results[0])

            # Return prediction AND previously entered values
            return render_template(
                'home.html',
                results=results[0],
                form_data=form_data
            )

        except ValueError:
            return render_template(
                'home.html',
                error="Please enter valid numerical scores.",
                form_data=form_data
            )

        except Exception as e:
            print("Prediction Error:", str(e))

            return render_template(
                'home.html',
                error="Prediction failed. Please check the server logs.",
                form_data=form_data
            )

    return render_template(
        'home.html',
        form_data={}
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
