# Use

From your station data to a CO2 forecast takes three steps. Each step is one
command typed in the terminal, inside the `aq_forecasting` folder (see
[Install](setup.md)).

!!! info "Coming soon"
    Steps 1 to 3 are being rebuilt and are not available in the current
    version. This page shows how they will work, so you can prepare your data.

## 1. Prepare your data

Export the measurements of your station (CO2, temperature, humidity, VOC) for
the whole period you have, and put the files in one folder **outside** the
`aq_forecasting` folder. The tool reads them from there; your data never
becomes part of the project.

**Tips for good forecasts**

- More history is better: several weeks at least, months if possible.
- Keep the station's regular interval (for example one reading every 10 minutes).
- Gaps are fine; the tool skips them instead of guessing values.

## 2. Train a model for your station

The tool learns the daily rhythm of your room from the past data. It keeps the
most recent part of the data aside to test itself, and it compares itself with a
simple rule ("the CO2 stays as it is now"). If it cannot beat that rule, it
tells you.

## 3. Get a forecast

The tool reads the latest readings and forecasts the next steps (for example
the next 12 readings, two hours at 10-minute intervals). If the latest readings
are incomplete or look unusual, it **refuses to forecast** and says why, rather
than giving a misleading number.

## Reading the results

- The forecast is a best estimate, not a guarantee; it is less certain the
  further ahead it looks.
- Compare it with what you see on the station. If they differ a lot, check the
  sensor and the [disclaimer](disclaimer.md).
