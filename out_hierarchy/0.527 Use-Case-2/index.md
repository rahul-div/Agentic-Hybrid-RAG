## 0.527 Use Case 2

DemandID = DEV\_SET01\_PROD2-at-DEV\_SET01\_DC2-32

The dependent demand ask date on DEV\_SET01\_INT6@DEV\_SET01\_PLANT2 SKU is on 26th September 2016. The planning is shown as below in the Demand Pegging view for the demand. It shows that the Step 2 starts 2 days after the completion of Step 1 and hence the total plan lead time is stretched from 10 days to 12 days.

|                     | 13-Sep 14-Sep 17-Sep   |    | 18-Sep   | 19-Sep   | 20-Sep   | 21-Sep   | 24-Sep   | 25-Sep   | 26-Sep   |
|---------------------|------------------------|----|----------|----------|----------|----------|----------|----------|----------|
| Efficiency Calendar | 1                      | 1  | 1        | 0        | 0        | 1        | 1        | 1        | 1        |
| Supply Plan         | STEP 1                 |    |          |          |          | STEP 2   |          |          | ASK      |

|               | 13-Sep 14-Sep 17-Sep 18-Sep 19-Sep 20-Sep 21-Sep 24-Sep 25-Sep 26-Sep   |
|---------------|-------------------------------------------------------------------------|
| Resource Load | R1 R2                                                                   |

