## 0.531 Use Case 6

Change both the Step 1 and Step 2 lead time in Network simulator for Demand DEV\_SET01\_PROD2-at-DEV\_SET01\_DC2-33 to 0 days and change the capacity for DEV\_SET01\_RES25 resource to 0 on 19th and 20th September from the Resource Workbench and simulate the scenario.

Planning will be executed as shown below and both the resources on Step 1 and Step 2 will be loaded on the Ask day. The plan start date will be on 21st September on the consumption date. This is shown in the demand pegging view below.

<!-- image -->

|                     | 12- Sep   | 13- Sep   | 14- Sep   | 15- Sep   | 16- Sep   | 17- Sep   | 18- Sep   | 19- Sep   | 20- Sep   | 21-Sep           |
|---------------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|------------------|
| Efficiency Calendar |           |           | 1         | 1         | 1         | 1         | 1         | 0         | 0         | 1                |
| Supply Plan         |           |           |           |           |           |           |           |           |           | ASK Start or End |
| Resource Load       |           |           |           |           |           |           |           |           |           | R1/R2            |

