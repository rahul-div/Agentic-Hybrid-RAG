## 0.530 Use Case 5

Change the Step 2 lead time in Network simulator for Demand DEV\_SET01\_PROD2-at-DEV\_SET01\_DC2-33 to 0 days and change the capacity for DEV\_SET01\_RES25 resource to 0 on 19th and 20 September from Resource Workbench and simulate the scenario.

Planning will be executed as shown below and the resource on Step 2 will be loaded on the day before the holiday as there is no resource capacity available on the holiday. The plan start will be moved ahead to 13th September. The consumption of INT6 still happens on the Monday, 21st September on the ask day. This is shown in the demand pegging view below.

<!-- image -->

|                     | 12- Sep   | 13- Sep   | 14- Sep   | 15- Sep   | 16- Sep   | 17- Sep   | 18-Sep   | 19- Sep   | 20- Sep   | 21- Sep   |
|---------------------|-----------|-----------|-----------|-----------|-----------|-----------|----------|-----------|-----------|-----------|
| Efficiency Calendar |           |           | 1         | 1         | 1         | 1         | 1        | 0         | 0         | 1         |
| Supply Plan         |           | STEP 1    |           |           |           |           | STEP 2   |           |           | ASK       |
| Resource Load       |           |           |           |           |           | R1        | R2       |           |           |           |

