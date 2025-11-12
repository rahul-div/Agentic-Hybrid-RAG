## 0.1169 Calculate independent demand priority using sigmoid

Independent demand priority is calculated based on attributes such as revenue, margin, demand priority, item priority, and demand need date. The independent demand priority calculation combines these different types of attribute priorities into one number priority for all independent demand.

Priority is calculated based on the sigmoid function, which uses the mean and standard deviation of the multiple set of attribute values to generate a single unit less number.

Note: Before you run the Calculate Sigmoid Priority process, ensure that you have generated forecast orders and the safety stock orders.

1. Open the Calculate Sigmoid Priority process page from the directory.
2. Select the Option Set that you want to run. See Run processes.
3. Specify the Start Date and Duration .
4. Select the Compute Distribution Statistics option if you want to calculate the distribution statistics for independent demand.
5. Select the Compute Calculated Priority option if you want to calculate the independent demand priority.
6. Select the Use Data Selection option if you want to run the process using a data selection.
7. Specify the Default Customer Order Priority , Default Forecast Order Priority , and Default Stock Order Priority .
8. Specify the Demand Need Date Weight , Demand PriorityWeight , DemandItem Priority Weight , Demand Unit Revenue Weight , and Demand Unit Margin Weight .
9. Select a predefined scenario against which you want to run the process.
10. Select a search to specify the data set applicable to this process. See Manage searches.
11. Click Actions &gt; Run . The process calculates priority for demand orders and updates the CalcPriority column in each of the demand order tables: FcstOrder, StockOrder, and CustOrder.

Note: If you do not define a valid ruleset, the Calculate Master Plan process uses the CalPriority as a default rule.

