## 0.975 l Time Effective Safety Stock

- o As Quantity : If selected, this process takes the accepted target value. If UseAsMinOnhand = ROP , then MinSSQty = AcceptedTarget -LeadTimeDmd . If UseAsMinOnhand = SS , then IOSKUPerformance:AcceptedTarget = SKUEffInventoryParam:MinSSQty .
- o As Coverage Duration : If selected, this process takes the value set from IOSKUPerformance: SSCov to SKUEffInventoryParam: SSCovDur .
- o Safety Stock as Bands : This option is enabled only when you select the As Coverage Duration or As Quantity options.

If this is selected, this process takes the IOSKUPerformance: SafetyStock value from the respective SKUs, and publishes it to the BandCovDur and BandQty columns of the SSBand table (in terms of quantity and coverage bands), for SKU: ReplenType = 4 or 5 .

- n Lower Bound : Minimum percentage of safety stock to determine the bands
- n Upper Bound : Maximum percentage of safety stock to determine the bands
- n Number of Bands : Number of bands in which the safety stock must be split (in equal intervals)

The following validations apply to the band values:

- l Lower bound must be &gt; 0 and &lt; upper bound and &lt; 100
- l Number of bands must be &gt; 0 and &lt; 99
- l Lower bound, upper bound, and number of bands must be integers

The specified lower and upper bound values are taken as the first and last band, respectively. The band is distributed in equal intervals between the lower and upper bounds, based on the specified number of bands.

- l Non Time Effective Safety Stock as Coverage Duration : If selected, this process publishes the first approved time bucket safety stock as coverage duration to the SKUSafetyStockParam: SSCov column.
- o If UseAdjustedCov = false , then SSCov is calculated as follows: SafetyStock/MeanDailyDmd
- o If UseAdjustedCov = true , then the safety stock coverage duration is computed based on the Adjusted Coverage Calculate Target Safety Stock process.

