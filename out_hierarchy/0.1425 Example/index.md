## 0.1425 Example:

A unique process resource, Make Resource, consists of the following packaging Resources:

- l Family Size Pack Resource
- l Fun Size Pack Resource
- l Regular Size Pack Resource

Each line has a unique production rate. The process and pack Resources are dependent and constrained by the lower capacity among them.

See the following figure and table.

Make

Resource

Farly

Size Pack

Resource

<!-- image -->

The bucket capacity of the Resources is given in the following table.

| Name of the Resource       |   Bucket capacity |
|----------------------------|-------------------|
| Family Size pack Resource  |                40 |
| Fun Size pack Resource     |                35 |
| Regular Size Pack Resource |                25 |
| Make Resource              |               100 |

In the previous figure, Make Resource is the critical resource. The Make Resource is shared among three production lines, Family Size Pack Resource, Fun Size Pack Resource, and Regular Size Pack Resource.

When you run the OPC process on the Make Resource, it should respect the bucket capacity of the following parallel dependent Resources (Pack Resources) while pulling the loads of a production line in any given bucket. If the bucket capacity is not respected, the stocks may pile up and as a result, the Pack Resource is overloaded.

In the previous table, the Make Resource has the total capacity of loading 100 units in a bucket (day). These 100 units are shared by the Pack Resources (Family, Fun, and Regular). As mentioned in the table, bucket capacity of the Family Size Pack Resource is 40 units, Fun Size Pack Resource is 35 units, and Regular Size Pack Resource is 25 units. Therefore, the OPC process should pull the load beyond the bucket capacity of the Pack Resources.

The logic of prioritizing the production families is still the same. However, while taking ahead the loads of production lines, OPC aligns the loads for each packaging resource by not exceeding the capacity of each resource.

Note : This logic is applicable only if the Resources are parallel dependent to the critical resource.

The output from OPC process for the critical resource and the parallel dependent resource is stored in the ProductionFamilyLoad and ProductionFamilySKULoad tables.

When you change the production family on the Make Resource, the changeover loss is deducted from the critical resource capacity. Also, changeover loss is deducted proportionally from the parallel dependent packaging Resources.

The following is an instance of the ProductionFamilyLoad table:

| Res                        | StartDate   | Load        | Change Over Load   |   ChgOver Occur | AllocCap   | Dur   |   IsFirm Load |   Load SeqNum |
|----------------------------|-------------|-------------|--------------------|-----------------|------------|-------|---------------|---------------|
| Fun Size Pack Resource     | 09/05/08    | 29,555. 56  | 2.444.44           |               1 | 29,555.56  | 1D    |             0 |             2 |
| Regular Size Pack Resource | 09/05/08    | 36,944. 44  | 3,055.56           |               1 | 36,944.44  | 1D    |             0 |             2 |
| Family Size Pack Resource  | 09/05/08    | 66,500. 00  | 5,500.000          |               1 | 66,500.00  | 1D    |             0 |             3 |
| Make Resource              | 09/05/08    | 133,000 .00 | 11,000.00          |               1 | 133,000.00 | 1D    |             0 |             3 |

In the table, on 09/05/2008 there is a changeover loss of 11,000 units that is deducted from the critical resource (Make Resource). This changeover loss is deducted proportionally (2,444.44, 3055.56, 5,550.00) from all three pack Resources.

