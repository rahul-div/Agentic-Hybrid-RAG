## 0.871 WMAPE Default Parameters

- l Default WMAPE : Default WMAPE value to use when WMAPE is neither calculated nor sourced externally.
- l Default WMAPE 1 : Default WMAPE value for possible End of Life (EOL) items. Set this if the total consumption is less than or equal to History Threshold , and the last consumption falls History Lag times the lower level calendar buckets back from the current demand post date.
- l Default WMAPE 2 : Default WMAPE value for possible New Product Introduction (NPI) items. Set this if the total consumption is less than or equal to History Threshold , and the last consumption falls less than History Lag times the lower level calendar buckets back from the current demand post date.
- l Default WMAPE 3 : Default WMAPE value when sales exists, but forecast is non-existent. Set this if the total forecast for all buckets is zero, but consumption exists.
- l Default WMAPE 4 : Default WMAPE value when forecast exists, but sales is non-existent. Set this if the total consumption for all buckets is zero, but forecast exists.
- l Default WMAPE 5 : Default WMAPE value for non-existent sales and forecast data. Set this if the total consumption and total forecast are zero.

- l Default WMAPE 6 : Default WMAPE value for insufficient number of sales observations. Set this if the forecast or consumption exists, but the consumption density is less than History Density Factor .
- l Default WMAPE 7 : Limit on the final WMAPE value calculated without bias adjustment. Set this if the final WMAPE value without adjusted forecast is greater than 1.5.
- l Default WMAPE 8 : Limit on the final WMAPE value calculated with bias adjustment. Set this if the final WMAPE value with adjusted forecast is greater than 1.5.
- l Minimum Bias : Minimum value of the tracking signal, beyond which the bias correction is applied. Bias correction is not applied within the range of Minimum Bias and Maximum Bias Bias or tracking signal refers to the tendency of the error to persist in a specific direction, calculated as follows:
- Σ (error)/(Σ(abs error)/number of buckets)
- l Maximum Bias : Maximum value of the tracking signal, beyond which the bias correction is applied. Bias correction is not applied within the range of Minimum Bias and Maximum Bias .
- l WMAPE Threshold Factor : Fraction of the WMAPE based on the lower level calendar to be compared with the WMAPE based on higher level calendar. This defines the threshold conditions to be considered during the final WMAPE calculations.
- l History Threshold : Minimum historical sales threshold value used to calculate the final WMAPE, which is set to Default WMAPE .
- l Forecast Threshold : Forecast bucket lag used to calculate the error.

Note : Forecast Threshold field is not used in this release.

- l History Lag : Threshold value to provide the number of acceptable missing history buckets, used to set Default WMAPE .
- l History Density Factor : If the ratio of the historical sales consumption points to the number of lower buckets for the item-locations, is less than this factor, the final WMAPE is set to Default WMAPE6 .

