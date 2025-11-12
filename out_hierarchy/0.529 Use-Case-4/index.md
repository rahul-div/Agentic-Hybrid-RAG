## 0.529 Use Case 4

Change the Step 2 lead time in Network simulator for Demand DEV\_SET01\_PROD2-at-DEV\_SET01\_DC2-33 to 0 days and simulate the scenario.

Planning will be executed as shown below and the Resource on Step 2 will be loaded on the first day of the holiday as there is resource capacity available. The consumption of INT6 will happen on the Monday, 21st September on the ask day. This is shown in the demand pegging view below.

|                     | 12- Sep   | 13- Sep   | 14- Sep   | 15- Sep   | 16- Sep   | 17- Sep   | 18- Sep   | 19-Sep   | 20- Sep   | 21- Sep   |
|---------------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|----------|-----------|-----------|
| Efficiency Calendar |           |           | 1         | 1         | 1         | 1         | 1         | 0        | 0         | 1         |
| Supply Plan         |           |           | STEP 1    |           |           |           |           | STEP 2   |           | ASK       |
| Resource Load       |           |           |           |           |           |           | R1        | R2       |           |           |

