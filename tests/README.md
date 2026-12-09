# Checking the forecast

Run `python -m unittest discover -s tests -v` from the repository root. The audit and target tests cover malformed data, missing hours and market time. The feature, load-window and heat-history tests check which observations are available at issuance. The weather tests exercise archive validation and gap recovery using a small offline fixture.

After `python -m forecasting`, run `python tests/verify_final.py`. This integration check compares every validation and follow-up forecast against the original four-city predictions by timestamp. Run it against the default configuration.
