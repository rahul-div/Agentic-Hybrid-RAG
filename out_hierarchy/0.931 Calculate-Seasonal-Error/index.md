## 0.931 Calculate Seasonal Error

(Hi, 1) - F(i, 1) 2

H(, j)

NumYears

DFU-based seasonality factor is calculated in order, as follows:

<!-- formula-not-decoded -->

<!-- formula-not-decoded -->

<!-- formula-not-decoded -->

Num FostPer

<!-- formula-not-decoded -->

Num FestPer

<!-- formula-not-decoded -->

<!-- formula-not-decoded -->

the case where DFU:NumYears is greater than 1, the matrix of the seasonality factor is calculated for the number of periods for each year. The final seasonality factor is an average of all seasonality factors for a specific period, as follows:

where:i = an index on the yearj = an index on the forecast period within the yearH (i, j) = the history for

period (i, j) (which is the sum of all forecast types based on the lag specified in DFU:SeasonErrorLagFor example, consider a case in which DFU:NumYears = 3 (with each year having 3 periods, as displayed:YearSF for Period 1SF for Period 2SF for Period 3SF for Period

4200322.5452004355620054444In this example the system has calculated the seasonality factor (SF) for each period of each year. After this calculation, the system calculates the average (see Perform the outlier test) seasonality factor across three years to calculate the final seasonality factor value for the period. Consequently, the final result is:YearSF for Period 1SF for Period 2SF for Period 3SF for Period 420063 i.e., (2 + 3 + 4) / 3 = 33.834.335

