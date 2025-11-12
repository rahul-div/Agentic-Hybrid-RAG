## 0.204 Pattern calendar

The pattern calendar allows you to set a specific pattern for a calendar. You can use the following predefined patterns.

- l Days of the week : Applies on specific days of the week.
- l Everyday : Applies on every day of the week that is from Monday to Sunday.
- l Every N Days : Repeats itself for every N days.
- l Weekdays : Applies on weekdays that are from Monday to Friday.
- l Weekends : Applies on weekends that are from Saturday and Sunday.
- l Day of the month : Applies on a specific day of the month.
- l Day of the year : Applies on a specific day of the year.
- l Every hour : Applies for every hour.
- l Every minute : Applies for every minute.

Note : The Every hour and Every minute patterns are applicable only for Reporting, Demand, Recommended shipments, and Review Calendars.

The pattern calendar supports the following calendar types:

| Calendar types     | Description                                                                                                    | Attributes       |
|--------------------|----------------------------------------------------------------------------------------------------------------|------------------|
| Reporting Calendar | Defines reporting periods such as weeks or months. Used for reporting data.                                    | Reporting Period |
| Master Calendar    | Defines closed periods. Used to close multiple calendars as a group without having to close them individually. | Open or Closed   |

| Calendar types                 | Description                                                                                                                                                                                    | Attributes                                                                                                                                                                                                 |
|--------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Demand Calendar                | Defines forecast periods used in fitting statistical models and calculating forecasts. Each DFU has its own Demand Calendar.                                                                   | Demand Period                                                                                                                                                                                              |
| Arrival or Shipping Calendar   | Determines when a location is open for receiving and for shipping.                                                                                                                             | Open or Closed                                                                                                                                                                                             |
| Allocation Calendar            | Defines the allocation profile for forecast of a period to other periods of different duration based on the allocation factor. For example, a monthly forecast can be allocated to four weeks. | Allocation Weight                                                                                                                                                                                          |
| Recommended Shipments Calendar | Defines the time and date at which the recommended shipments must be shipped from a source SKU.                                                                                                | Recommended Shipment Period                                                                                                                                                                                |
| Production Calendar            | Defines the periods when production can and cannot be completed. The system uses this calendar when generating planned orders.                                                                 | Open or Closed                                                                                                                                                                                             |
| Production Capacity Calendar   | Defines the resource capacity available for each period.                                                                                                                                       | l Avail l OvertimeAvail-Level1 l OvertimeAvail-Level2 l OvertimeAvail-Level3 l Cost l OvertimeCost-Level1 l OvertimeCost-Level2 l OvertimeCost-Level3 l MinUtilization l IdealUtilization l MaxUtilization |
| Working Calendar               | Defines the periods when the location is open for loading and unloading an order for the item.                                                                                                 | Open or Closed                                                                                                                                                                                             |
| Review Calendar                | Identifies open instances on the source SKU's order review cycle and specifies when the orders can be placed.                                                                                  | ReportingPeriod                                                                                                                                                                                            |

| Calendar types                      | Description                                                                                                             | Attributes                                                        |
|-------------------------------------|-------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------|
| Order Review Calendar               | Network calendar used to understand the vendor specific dates.                                                          | Forced As Needed Closed                                           |
| Storage Calendar                    | Stores time phased storage related attributes.                                                                          | StorageUnits StorageSurplus units StorageCost StorageSurplusCost  |
| Yield Calendar                      | Stores time phased yield for parent, subordinate, and co-products.                                                      | Yield Adjustment Factor                                           |
| Production Rate Efficiency Calendar | Stores time phased production rates for the resources.                                                                  | ProdRate Adjustment Factor                                        |
| Price Calendar                      | Stores time phased price.                                                                                               | SellingPrice                                                      |
| Production Family Calendar          | Specifies the time phased campaign planning constraints.                                                                | Max Starts Per Bucket Max Num Change Over Campaign Working Bucket |
| Product Mix Calendar                | Stores minimum and maximum limit of the quantity to be planned or the resource capacity to be consumed for a SKU group. | ProdMix Min Alloc Factor ProdMix Max Alloc Factor                 |

