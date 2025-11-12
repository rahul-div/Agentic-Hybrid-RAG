## 0.877 Percentage Masking

Percentage masking is computed as follows:

1. Calculate the ratio of historical actual to forecast demand for all the buckets and sort the data in ascending order.

2. If there are any equal ratio values for certain date buckets, then calculate the absolute error of forecast to historical actual (abs(forecast-historical actual)) for these equal ratio values and arrange in descending order among themselves.
3. If there are any buckets with equivalent or identical ratio and absolute error value, arrange this data in descending order of dates among themselves.
4. Once done, discard the data of the first MSEMaskMinVal percentage data points and the last MSEMaskMaxVal percentage data points.

For example, if you enter the following data:

MSEMaskOpt= 2 and MSEMaskMinVal= 25 and MSEMaskMaxVal= 80

or

ErrorMaskOpt= 2 and ErrorMaskMinVal= 25 and ErrorMaskMaxVal= 80

The number of observation points= 5.

| Date       |   Historical Actual |   Forecast |
|------------|---------------------|------------|
| 01/01/2017 |                2000 |       1500 |
| 02/01/2017 |                 100 |        500 |
| 03/01/2017 |                 200 |       1000 |
| 04/01/2017 |                2000 |       3000 |
| 05/01/2017 |                2000 |       1500 |

From the above input, if you are interested to remove the least 25% and the most 80% data points as outliers, then

Least = FLOOR ((25*5)/100) = 1 (25% data points out of 5)

Most = CEIL ((80*5)/100) = 4 (80% data points out of 5)

From the above calculated data points, the process removes the least one data record and the most one data record as outliers for percentage masking.

Total data points - most calculated value is 5-4=1 record

As mentioned, the process calculates the ratio of historical actuals to forecast for all the buckets and sorts the data in ascending order.

| Date       |   Historical Actual |   Forecast |   Ratio |
|------------|---------------------|------------|---------|
| 02/01/2017 |                 100 |        500 |    0.2  |
| 03/01/2017 |                 200 |       1000 |    0.2  |
| 04/01/2017 |                2000 |       3000 |    0.66 |
| 01/01/2017 |                2000 |       1500 |    1.33 |

| Date       |   Historical Actual |   Forecast |   Ratio |
|------------|---------------------|------------|---------|
| 05/01/2017 |                2000 |       1500 |    1.33 |

For the buckets 02/01/2017 and 03/01/2017 and buckets 01/01/2017 and 05/01/2017 the calculated ratio value is the same. The process computes the absolute error of forecast and historical actual for the buckets with the same ratio and sorts the data in descending order of the calculated value.

For the bucket 02/01/2017, abs(200-1000)=800.

| Date       |   Historical Actual |   Forecast |   Ratio |   Abs Error |
|------------|---------------------|------------|---------|-------------|
| 03/01/2017 |                 200 |       1000 |    0.2  |         800 |
| 02/01/2017 |                 100 |        500 |    0.2  |         400 |
| 04/01/2017 |                2000 |       3000 |    0.66 |        1000 |
| 01/01/2017 |                2000 |       1500 |    1.33 |         500 |
| 05/01/2017 |                2000 |       1500 |    1.33 |         500 |

As the buckets 01/01/2017 and 05/01/2017 have the same ratio and absolute error, the data is sorted based on the dates for these records.

| Date       |   Historical Actual |   Forecast |   Ratio |   Abs Error |
|------------|---------------------|------------|---------|-------------|
| 03/01/2017 |                 200 |       1000 |    0.2  |         800 |
| 02/01/2017 |                 100 |        500 |    0.2  |         400 |
| 04/01/2017 |                2000 |       3000 |    0.66 |        1000 |
| 05/01/2017 |                2000 |       1500 |    1.33 |         500 |
| 01/01/2017 |                2000 |       1500 |    1.33 |         500 |

From the resultant sorted data, the process removes the least and most data points from the above output.

| Date       |   Historical Actual |   Forecast |   Ratio |   Abs Error | Resultant   |
|------------|---------------------|------------|---------|-------------|-------------|
| 03/01/2017 |                 200 |       1000 |    0.2  |         800 | Masked      |
| 02/01/2017 |                 100 |        500 |    0.2  |         400 | Valid       |
| 04/01/2017 |                2000 |       3000 |    0.66 |        1000 | Valid       |
| 05/01/2017 |                2000 |       1500 |    1.33 |         500 | Valid       |
| 01/01/2017 |                2000 |       1500 |    1.33 |         500 | Masked      |

From the above result, the data for buckets 03/01/2017 and 01/01/2017 is masked and the data only for buckets 02/01/2017, 04/01/2017 and 05/01/2017 is used in the computation of WMAPE.

