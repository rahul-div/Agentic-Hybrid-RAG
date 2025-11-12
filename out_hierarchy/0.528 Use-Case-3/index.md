## 0.528 Use Case 3

DemandID = DEV\_SET01\_PROD2-at-DEV\_SET01\_DC2-33

The dependent demand ask date on DEV\_SET01\_INT6@DEV\_SET01\_PLANT2 SKU is on 21st September 2016 which is just after the holidays. The planning is shown as below in the Demand Pegging view for the demand. It shows that the Step 2 ends earlier before the holiday starts but the consumption occurs only after the holidays, so the lead time of the plan order is not stretched in this case but inventory is carried for 2 days of the holidays and the consumption happens right after the holidays.

|                     | 9-Sep   | 13-Sep 14-Sep   | 15-Sep   | 16-Sep   | 17-Sep   | 18-Sep   | 19-Sep   | 20-Sep   | 21-Sep   |
|---------------------|---------|-----------------|----------|----------|----------|----------|----------|----------|----------|
| Efficiency Calendar |         | 1               | 1        | 1        | 1        | 1        | 0        | 0        | 1        |
| Supply Plan         | STEP 1  | STEP 2          |          |          |          |          |          |          | ASK      |
| Resource Load       | R1      | R2              |          |          |          |          |          |          |          |

