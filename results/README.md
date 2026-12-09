# Reading the results

Use [final/metrics.csv](final/metrics.csv) for submission figures. Compare rows within the same split and group. MAE, RMSE and signed bias are in MW; MAPE is a percentage. Hourly predictions include the actual demand, MLP prediction and previous-week benchmark on matching rows.

The remaining folders contain the evidence for individual experiments. Some use fewer cities, different training years or fewer eligible hours. In particular, [mlp](mlp/) contains the earlier three-city network and [sudbury](sudbury/) contains the four-city reference used in the regression check. [The experiment index](../experiments/README.md) maps questions to commands and results.
