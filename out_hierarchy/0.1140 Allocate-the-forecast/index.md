## 0.1140 Allocate the forecast

The forecasting and planning periods are often different, so an allocation calendar can be used to spread the forecast for each SKU across the planning period. The allocation calendar defines the allocation profile, while the calendar that you specify on the  Calculate Net Forecast Error process page distributes the forecast of SKU into buckets.

You can have a forecast in weekly periods and an allocation calendar in daily periods. To ensure that the forecast is allocated accurately, the allocation calendar must use the same or smaller periods than the forecast periods. For example: a forecast in daily periods will not be allocated accurately using a weekly allocation calendar, but a forecast in weekly periods will be allocated accurately with an allocation calendar in daily periods.

The allocation weight (CalData:AllocWgt) is used to spread the forecast. For each forecast period, the system adds the allocation weights for all rows whose time periods fall within the forecast period. The forecast for each period in the calendar is calculated as:

Forecast for profile period = Total Forecast * (Factor for profile period / Sum of all factors)

For example: you can create a weekly profile calendar that spreads the forecast into daily periods using these allocation weights starting with Day 1: 0, 10, 30, 40, 10, 10, 0. If you have three forecasts that you must spread to a daily number, then these forecasts have the following quantities and durations:

| Forecast   |   Quantity Start Date/time | Quantity Start Date/time   | Duration   |
|------------|----------------------------|----------------------------|------------|
| Forecast 1 |                       1000 | Day 1 00:00                | 7D         |
| Forecast 2 |                        500 | Day 4 00:00                | 2D         |
| Forecast 3 |                        300 | Day 5 00:00                | 1D         |

Forecast 1 has the same duration as that defined in the calendar, so the system uses all the allocation weights to spread it from a single weekly forecast to a forecast for each day. The system has calculated the value of Forecast 1 for Day 2 as:

- l 1000 * (10/100) = 100

For Forecast 2, which covers Days 4 and 5, the system calculates the forecast for Day 4 as:

- l 500 * (40/50) = 400

The resulting spreads of all three forecasts, and the daily total forecast, are:

| Period   |   Alloc. Weight | Spread 1   | Spread 2   | Spread 3   |   Total Spread |
|----------|-----------------|------------|------------|------------|----------------|
| Day 1    |               0 |            |            |            |              0 |
| Day 2    |              10 | 100        |            |            |            100 |
| Day 3    |              30 | 300        |            |            |            300 |
| Day 4    |              40 | 400        | 400        |            |            800 |
| Day 5    |              10 | 100        | 100        | 300        |            500 |

| Period   |   Alloc. Weight Spread 1 | Alloc. Weight Spread 1   | Spread 2   |   Total Spread |
|----------|--------------------------|--------------------------|------------|----------------|
| Day 6    |                       10 | 100                      |            |            100 |
| Day 7    |                        0 |                          |            |              0 |

To set up the allocation calendar, data must be entered in the Cal, CalData, and SKUDemandParam tables.

