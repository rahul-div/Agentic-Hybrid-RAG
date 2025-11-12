## 2.92 Approach

1. In Segmentation Workbench, in Segmentation Type, create a segmentation called as Seg\_ FcstVolMarginRev with SKU as the segmentation type and click Save .
2. In Segmentation Attributes:
- a. In Available Attributes , select the check box corresponding to the following attributes:
4. l Item Cumulative Forecast Quantity
5. l Item Forecast Margin
6. l Item Forecast Revenue

These attributes are then moved to Selected Attributes .

- b. Click Save .
- c. Click Run Pre-Segmentation .
3. In the Pre-Segment Portfolio process page:
- a. In Start Date , enter or select the date as 1/1/20 .
- b. In Duration , enter 181D to process the forecasted data of the next 6 months.
- c. From Segmentation Name , select Seg\_FcstVolMarginRev .
- d. Click Run .
4. In Segmentation Workbench, in Segmentation Attributes, click Next .
5. In Define Rules, define the following rules for the attributes and save:

| Attribute                         | Rule Name   |   Value | Description                                                                                              |
|-----------------------------------|-------------|---------|----------------------------------------------------------------------------------------------------------|
| Item Cumulative Forecast Quantity | Fast Movers |      80 | Categorize the SKUs whose cumulative forecast quantity contributes to 80% of the business.               |
| Item Cumulative Forecast Quantity | Slow Movers |     100 | Categorize the SKUs whose cumulative forecast quantity contributes to the remaining 20% of the business. |

| Attribute             | Rule Name    |   Value | Description                                                       |
|-----------------------|--------------|---------|-------------------------------------------------------------------|
| Item Forecast Margin  | High Margin  | 3020000 | Categorize the SKUs with a margin between $1500001 and $3020000.  |
| Item Forecast Margin  | Low Margin   | 1500000 | Categorize the SKUs with a margin less than $1500000.             |
| Item Forecast Revenue | High Revenue | 5000000 | Categorize the SKUs with a revenue between $2000001 and $5000000. |
| Item Forecast Revenue | Low Revenue  | 2000000 | Categorize the SKUs with a revenue less than $2000000.            |

6. Run the Segment Portfolio process for Seg\_FcstVolMarginRev by selecting the Apply Segmentation check box.
7. In Segmentation Workbench, in Criticality Groups, define the following groups and save:
8. Run the Segment Portfolio process for Seg\_FcstVolMarginRev by selecting the Apply Criticality Matrix check box.
9. In Segmentation Workbench, in Review Output, the pie chart of the segmented data is displayed.

| Group                        |   Group Weight | Expression                                                                               |
|------------------------------|----------------|------------------------------------------------------------------------------------------|
| High Margin - High Revenue   |              1 | Item Forecast Margin = High Margin AND Item Forecast Revenue = High Revenue              |
| High Margin - High Quantity  |              2 | Item Forecast Margin = High Margin AND Item Cumulative Forecast Quantity = Fast Movers   |
| High Quantity - High Revenue |              3 | Item Cumulative Forecast Quantity = Fast Movers AND Item Forecast Revenue = High Revenue |
| Low Quantity - Low Margin    |              4 | Item Cumulative Forecast Quantity = Slow Movers AND Item Forecast Margin = Low Margin    |

Click Toggle Search , and then click Search . The grid is populated as follows:

<!-- image -->

| Item   | Loc    | Demand Group   | Criticality Group            | Item Cumulative Forecast Quantity   | Item Forecast Margin   | Item Forecast Revenue   |
|--------|--------|----------------|------------------------------|-------------------------------------|------------------------|-------------------------|
| Item1  | Store1 |                | Low Quantity - Low Margin    | Slow Movers                         | Low Margin             | Low Revenue             |
| Item2  | Store2 |                | Low Quantity - Low Margin    | Slow Movers                         | Low Margin             | Low Revenue             |
| Item3  | Store3 |                | High Margin - High Revenue   | Fast Movers                         | High Margin            | High Revenue            |
| Item4  | Store4 |                | High Quantity - High Revenue | Fast Movers                         | Low Margin             | High Revenue            |
| Item5  | Store2 |                | High Margin - High Revenue   | Fast Movers                         | High Margin            | High Revenue            |

10. In Select Parameters, in Available Parameters , select the check box corresponding to the Target Service Level (Percentage) parameter and click Save .
11. In Review Groups, enter the following service levels for the criticality groups:
3. l High Margin - High Revenue : 99
4. l High Margin - High Quantity : 98
5. l High Quantity - High Revenue : 95
6. l Low Quantity - Low Margin : 90
7. l Default : 80
12. Run the Segment Portfolio process for Seg\_FcstVolMarginRev by selecting the Set Parameters check box.

Vendor

ITEM1@CDC

