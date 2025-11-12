## 0.526 Use Case 1

DemandID = DEV\_SET01\_PROD2-at-DEV\_SET01\_DC2-31

The dependent demand ask date on DEV\_SET01\_INT6@DEV\_SET01\_PLANT2 SKU is on 22nd September 2016. The planning is shown as below in the Demand Pegging view for the demand. It shows that the Step 2 lead time is stretched from 5 days to 7 days.

|                     | 10- Sep   | 14- Sep   | 15-Sep   | 16-Sep   | 17- Sep   | 18- Sep   | 19- Sep   | 20- Sep   | 21- Sep   | 22- Sep   |
|---------------------|-----------|-----------|----------|----------|-----------|-----------|-----------|-----------|-----------|-----------|
| Efficiency Calendar | 1         | 1         | 1        | 1        | 1         | 1         | 0         | 0         | 1         | 1         |
| Supply Plan         | STEP 1    | STEP 1    | STEP 2   | STEP 2   | STEP 2    | STEP 2    | STEP 2    | STEP 2    | STEP 2    | ASK       |
| Resource Load       | R1        |           | R2       |          |           |           |           |           |           |           |

