## 0.532 Use Case 7

Change both the Step 1 and Step 2 lead time in Network simulator for Demand DEV\_SET01\_PROD2-at-DEV\_SET01\_DC2-33 to 0 days and pull in the demand due date by 1 day so that the JIT ask for INT6 comes on 20th September and simulate the scenario.

Planning will be executed as shown below and both the resources on Step 1 and Step 2 will be loaded on the day before the holidays even though there is capacity available during the holiday. The plan start date will be 18th September on consumption will be on 20th September. This is shown in the demand pegging view below.

<!-- image -->

|                     | 12- Sep   | 13- Sep   | 14- Sep   | 15- Sep   | 16- Sep   | 17- Sep   | 18-Sep      | 19- Sep   | 20- Sep   |
|---------------------|-----------|-----------|-----------|-----------|-----------|-----------|-------------|-----------|-----------|
| Efficiency Calendar |           |           | 1         | 1         | 1         | 1         | 1           | 0         | 0         |
| Supply Plan         |           |           |           |           |           |           | Start / End |           | ASK       |
| Resource Load       |           |           |           |           |           |           | R1/R2       |           |           |
| End on Hand         |           |           | 0         | 0         | 0         | 0         | 0           | 100       | 0         |

