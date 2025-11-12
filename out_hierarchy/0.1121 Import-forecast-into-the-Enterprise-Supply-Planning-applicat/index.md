## 0.1121 Import forecast into the Enterprise Supply Planning application

Forecast can originate from Demand or any forecasting system.

If the forecast originates from the Demand application, the DFU forecast comes into ESP through the DFUtoSKU relationship. This mapping is defined in the DFUToSKU table. To transfer forecasts from DFU to SKU, run the Transfer Forecast process.

1. Open the Field descriptions from the Directory.
2. Select the Option Set that you want to run. See Run processes.
3. Specify the DFU to SKU transfer start date and end date.
4. Select Use Search to run the process with the search criteria specified in the Run With field.
5. Select Transfer Forecast to transfer the forecast (stored in the Fcst table) at the DFU level to a forecast at the SKU level according to the relationship defined in the DFUToSKU table.
6. Select Transfer Season Error to transfer the seasonality error factor at the DFU level to a seasonality error factor at the SKU level (the DFUToSKUSeasonErr table) according to the relationship defined in the DFUToSKU table.
7. Select a predefined scenario against which you want to run the process.
8. Select a search to specify the data set applicable to this process. See Manage searches.
9. Click Actions &gt; Run . The mapped forecast is stored in the DFUToSKUFcst table.

If the forecast originates in another forecasting system, the SKU forecast must be imported into the SKUExternalFcst table. This is usually performed as part of a batch process. See the Supply Chain Planning and Optimization Installation/Administration Guide .

Transfer Forecast process page

Use this page to run the Transfer Forecast process.

Note : Option set names are case sensitive.

Depending on the options you select, the Transfer Forecast process does either or both of the following:

- l Transfers the forecast at the DFU level to a forecast at the SKU level, according to the relationship defined in the DFUToSKU table.

- l Transfers the seasonality error factor at the DFU level to a seasonality error factor at the SKU level according to the relationship defined in the DFUToSKU table.

The results of this process are recorded in the DFUToSKUFcst table. The process maps forecast records whose start date is equal to or greater than the process start date and less than the process end date.

