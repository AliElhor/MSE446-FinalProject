# Correcting an older model

Compare a second model trained on an older model's errors with a model fitted directly to demand. [metrics.csv](metrics.csv) gives hourly errors; [peak_timing.csv](peak_timing.csv) gives peak-time errors on complete days.

Run `python -m experiments.compare_correction` after shared preparation and `experiments.train_weather`. See [the experiment guide](../../experiments/README.md#weather-summer-peaks-and-load-history).
