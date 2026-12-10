# Reference predictions

`final/validation_predictions.csv.gz` and `final/test_predictions.csv.gz` are the original three-city/four-city comparison predictions, moved unchanged from `results/sudbury/`. The `Add Sudbury` column is the four-city reference used by `tests/verify_final.py`.

Keep these independent of generated results. Running the forecasting pipeline does not replace them. The checker compares target timestamps, observed demand and every four-city prediction.
