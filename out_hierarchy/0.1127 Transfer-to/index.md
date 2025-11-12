## 0.1127 Transfer to

Specify where you want to transfer the forecast.

- l SKU Forecast: Select this option to transfer the SKU level forecast to the DFUToSKUFcst table. The process maps forecast records whose start date is equal to or greater than the process start date and falls within the duration specified. The results of this process are stored in the DFUToSKUFcst table.
- l E3 Forecast: Select this option to transfer 52 buckets of the SKU level forecast, beginning from the specified start date, to the DFUTOE3FCST table.
- l Space Management: Select this option to transfer the DFU forecast to the DFUToItxFcst table. The DFU forecast data to be transferred begins from the specified start date and falls within the given duration. The DFUToItxFcst table transfers this forecast to Intactix Space Management.

Note : Restart the Nodepool in order to reflect changes in System Properties FiscYrStart.

- l Work Force Management: Select this option to transfer forecast values to the DFUToWFMFcst table. The DFU forecast data to be transferred begins from the specified start date and falls within the given duration. The DFUToWFMFcst table then transfers this forecast to Workforce Management.

Note : Records in the DFUToWFMFcst table are overwritten every time the calendar is changed. The Transfer Forecast process clears previous records and saves new records by grouping them according to calendar and start date in the DFUToWFMFcst table.

- l Enterprise Planning : Select this option to transfer forecast values to the DFUToEPFcst table. The DFU forecast data to be transferred begins from the specified start date and falls within the given duration. The DFUToEPFcst table then transfers this forecast to Enterprise Planning.

Note : Only the total forecast values are transferred to the DFUToEPFcst table.

Note : The search for this process is SKU-based when you select SKU Forecast , E3 Forecast or Space Management option and it is DFU-based when you select Work Force Management or Enterprise Planning option.

