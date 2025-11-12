## 2.1588 Monitor the status of a load

Load status can be dynamically determined, as each load has one or more user defined UOMs. UOMs are defined by transportation modes and all items should have non-zero values defined in the UOMCategoryConvFactor table that provides the conversion factors for each appropriate UOM.

For example, transportation mode Truck1 has pallets, wgt, and caw defined. LTL has cube and caw. Rail has pallets, weight and caw. UOMs are defined for these transportation modes. If the recommended search yields these items then the conversion columns are automatically defined as shown in the following table:

|   Item | Source   | Dest   | Trans Mode   | Ship date   | Arrival date   |   Qty |   Pallets | Cube   |   Wgt |   Caw |
|--------|----------|--------|--------------|-------------|----------------|-------|-----------|--------|-------|-------|
|      1 | V1       | DC1    | TRUCK1       | 05/01/2004  | 05/04/2004     |  1000 |        10 |        |    50 |    25 |

(Sum of (Each assigned RecShip or VLL / UOM conv))

[(Sum of (Each assigned RecShip or VLL / UOM conv)) / Total UOM Capacity) * 100]

|   Item | Source   | Dest   | Trans Mode   | Ship date   | Arrival date   |   Qty | Pallets   | Cube   | Wgt   |   Caw |
|--------|----------|--------|--------------|-------------|----------------|-------|-----------|--------|-------|-------|
|      2 | V1       | DC1    | TRUCK1       | 05/02/2004  | 05/05/2004     |  1000 | 10        |        | 50    |    25 |
|      3 | V1       | DC1    | TRUCK1       | 05/03/2004  | 05/06/2004     |  1000 | 10        |        | 50    |    25 |
|      4 | V1       | DC1    | LTL          | 05/01/2004  | 05/06/2004     |  1000 |           | 100    |       |    25 |
|      5 | V1       | DC1    | LTL          | 05/02/2004  | 05/07/2004     |  1000 |           | 100    |       |    25 |
|      6 | V1       | DC1    | LTL          | 05/03/2004  | 05/08/2004     |  1000 |           | 100    |       |    25 |
|      7 | V1       | DC1    | RAIL         | 05/01/2004  | 05/08/2004     |  1000 | 10        |        | 50    |    25 |
|      8 | V1       | DC1    | RAIL         | 05/02/2004  | 05/09/2004     |  1000 | 10        |        | 50    |    25 |

At the vehicle load level, total quantity and total percentage for each UOM are available.

Total percentage for each UOM is the sum of all assigned recommended shipments and vehicle load lines on that load quantity / UOM conversion.

Display UOM% Full is calculated as follows:

This value is displayed for each UOM assigned to that transportation mode.

Display UOM Total is calculated as follows:

1. Ensure the appropriate properties are set on the Load Manager Properties page: General tab.
2. Note the display of the dynamically generated Load Status page providing statistics from the load with which you are working.
3. Note the status of each load on the Load Manager page:
4. l A red status icon, Over Capacity , specifies the load status as overloaded.
5. l A green status icon, Capacity , specifies the load status as not yet filled to capacity.

