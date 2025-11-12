## 2.96 Approach

1. On the Item table, create a user-defined column, UDC\_ItemCategory (component). For information, see Platform OnLine Expert .
2. In the Hierarchy Manager page:

Ensure that you define the hierarchy and hierarchy level in the Hierarchy Manager page before configuring the sub-segmentation for the attribute. For information on hierarchy, see Platform OnLine Expert .

- a. Click Add New Dimension .
- b. In the Dimension name field, enter Dim\_ItemCategory .
- c. From the Dimension schema and table drop-down list, select SCPO and Item .
- d. In the Hierarchy pane, in the Hierarchy name field, enter Hier\_ItemCategory .
- e. In the Hierarchy level pane:
- i. In the Level name field, enter HierLevel\_ItemCategory .
- ii. In the Hierarchy level table and column drop-down lists, select Item and UDC\_ ItemCategory .
- f. Click Done .
- g. Click Refresh .
3. Update the UDC\_ItemCategory column in the Item table as follows:
4. In Segmentation Workbench, in Segmentation Type, create a segmentation called as SegSub\_ FcstVolMarginRev with SKU as the segmentation type and click Save .
5. In Segmentation Attributes:
- a. In Available Attributes , select the check box corresponding to the following attributes:
14. l Item Cumulative Forecast Volume
15. l Item Forecast Margin
16. l Item Forecast Revenue

| Item   | UDC_ItemCategory   | Descr           |
|--------|--------------------|-----------------|
| Item1  | SHOCK-ABSORBERS    | SHOCK-ABSORBERS |
| Item2  | SHOCK-ABSORBERS    | SHOCK-ABSORBERS |
| Item3  | SHOCK-ABSORBERS    | SHOCK-ABSORBERS |
| Item4  | ENGINE-CASE        | ENGINE-CASE     |
| Item5  | ENGINE-CASE        | ENGINE-CASE     |

These attributes are then moved to Selected Attributes .

- b. Click Save .
- c. Click Run Pre-Segmentation .
6. In the Pre-Segment Portfolio process page:
- a. In Start Date , enter or select the date as 1/1/20 .
- b. In Duration , enter 181D to process the forecasted data of the next 6 months.
- c. From Segmentation Name , select SegSub\_FcstVolMarginRev .
- d. Click Run .
7. In Segmentation Workbench, in Segmentation Attributes:
- a. Select the check box corresponding to the Item Cumulative Forecast Quantity attribute and click Configure Sub-Segment .
- b. From the Dimension , Hierarchy , and Level drop-down lists, select Dim\_ItemCategory , Hier\_ItemCategory , and HierLevel\_ItemCategory respectively.
- c. Click Done .
- d. Click Save and then click Next .
8. In Define Rules, define the following rules for the attributes and save:

Note : Ensure that you deselect any selection from the Sub Segments drop-down list, if the sub-segments are defined, to add or delete a rule for the entire segmentation run.

| Attribute                         | Rule Name   |   Value | Description                                                                                              |
|-----------------------------------|-------------|---------|----------------------------------------------------------------------------------------------------------|
| Item Cumulative Forecast Quantity | Fast Movers |      80 | Categorize the SKUs whose cumulative forecast quantity contributes to 80% of the business.               |
| Item Cumulative Forecast Quantity | Slow Movers |     100 | Categorize the SKUs whose cumulative forecast quantity contributes to the remaining 20% of the business. |
| Item Forecast Volume              | Fast Movers |   90000 | Categorize the SKUs with a volume between 40001 and 90000 units.                                         |
| Item Forecast Volume              | Slow Movers |   40000 | Categorize the SKUs with a volume less than 40000 units.                                                 |
| Item Forecast Margin              | High Margin | 3020000 | Categorize the SKUs with a margin between $1500001 and $3020000.                                         |

| Attribute             | Rule Name    |   Value | Description                                                       |
|-----------------------|--------------|---------|-------------------------------------------------------------------|
| Item Forecast Margin  | Low Margin   | 1500000 | Categorize the SKUs with a margin less than $1500000.             |
| Item Forecast Revenue | High Revenue | 5000000 | Categorize the SKUs with a revenue between $2000001 and $5000000. |
| Item Forecast Revenue | Low Revenue  | 2000000 | Categorize the SKUs with a revenue less than $2000000.            |

Note : To refresh the graph related to an attribute, select a value from the Sub-Segment dropdown list.

9. Run the Segment Portfolio process for Seg\_FcstVolMarginRev by selecting the Apply Segmentation check box.
10. In Segmentation Workbench, in Criticality Groups, define the following groups and save:
11. Run the Segment Portfolio process for Seg\_FcstVolMarginRev by selecting the Apply Criticality Matrix check box.
12. In Segmentation Workbench, in Review Output, the pie chart of the segmented data is displayed.

| Group                        |   Group Weight | Expression                                                                               |
|------------------------------|----------------|------------------------------------------------------------------------------------------|
| High Margin - High Revenue   |              1 | Item Forecast Margin = High Margin AND Item Forecast Revenue = High Revenue              |
| High Margin - High Quantity  |              2 | Item Forecast Margin = High Margin AND Item Cumulative Forecast Quantity = Fast Movers   |
| High Quantity - High Revenue |              3 | Item Cumulative Forecast Quantity = Fast Movers AND Item Forecast Revenue = High Revenue |
| Low Quantity - Low Margin    |              4 | Item Cumulative Forecast Quantity = Slow Movers AND Item Forecast Margin = Low Margin    |

Click Toggle Search , and then click Search . The grid is populated as follows:

| Item   | Loc    | Demand Group   | Criticality Group          | Item Cumulative Forecast Quantity   | Item Forecast Margin   | Item Forecast Revenue   |
|--------|--------|----------------|----------------------------|-------------------------------------|------------------------|-------------------------|
| Item1  | Store1 |                | Low Quantity - Low Margin  | Slow Movers                         | Low Margin             | Low Revenue             |
| Item2  | Store2 |                | Default                    | Fast Movers                         | Low Margin             | Low Revenue             |
| Item3  | Store3 |                | High Margin - High Revenue | Fast Movers                         | High Margin            | High Revenue            |
| Item4  | Store4 |                | Low Quantity - Low Margin  | Slow Movers                         | Low Margin             | High Revenue            |
| Item5  | Store2 |                | High Margin - High Revenue | Fast Movers                         | High Margin            | High Revenue            |

