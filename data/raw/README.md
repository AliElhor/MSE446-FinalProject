# Source archives

`official/` contains the annual IESO inputs. Downloaded Open-Meteo JSON is cached in a local `weather/` folder. The final pipeline reads the combined CSV in [data/weather](../weather/README.md), so it does not need the JSON cache.
