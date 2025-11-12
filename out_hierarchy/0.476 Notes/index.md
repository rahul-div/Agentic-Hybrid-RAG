## 0.476 Notes :

- l You cannot open multiple Measure Manager tabs.
- l The user defined measures created in the Hist and Fcst tables are read-only measures.
- l The Aggregation Types supported while creating user defined measures are Summation/Proportional, Summation/Relative, Summation/Relative-Delta, and Formula/Indirect. For more information on aggregation types, refer to Aggregation types for user defined measures in Demand OnLine Expert .
- l Non-duration based measures are not supported. If a user defined measure is used while measure creation, the measure should have "Duration" column.
- l While creating a user defined measure, if a table has DmdGroup and/or Cust columns then application considers customer dimension as mentioned below:
- l Date fields are not considered in Inherit type of measures.

| Column                 | Customer Dimension   |
|------------------------|----------------------|
| Only DmdGroup          | DmdGroup             |
| Only Cust              | Cust                 |
| Both DmdGroup and Cust | Cust                 |

