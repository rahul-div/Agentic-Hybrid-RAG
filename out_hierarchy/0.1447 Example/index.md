## 0.1447 Example :

See the figure and table in Respect parallel dependent resources in OPC. Make resource is a critical resource and has 144,000 units of capacity for each day. Family size pack resource, Regular size pack resource, and Fun size pack resource are parallel dependent resources and have 72,000, 40,000, 32,000 units for each day respectively. On 09/05/2008, the allocated capacity for each pack resource is created after deducting the changeover loss or time loss. This allocated capacity is respected in the follow on master plan run while loading the pack resource. If it is not respected, the follow on master plan run can load 72,000 units of the Family size pack resource though allocated capacity is 66,500 units.

In order to incorporate this, the follow on master plan run reviews the changeover loss record for the pack resource in the ResLoadDetail table. If the record exists, the ResloadDetail:LoadQty (which is changeover loss in this case) is deducted from the max capacity of pack resource for that period and consider this as a capacity for pack resource while planning.

In the previous example, if you consider Family size pack resource, the Publish process in publish mode inserts the changeover record for this resource, which is ResloadDetail:LoadQty = 5,500 (changeover loss) on 09/05/2008. On 09/05/2008, the follow on master plan run considers the capacity of Family size pack resource as 72,000-5,500=66500. Therefore, it cannot load this resource beyond 66,500 resource units.

Allocated capacity of the make resource is respected as you create a virtual parallel dependent resource to this with the capacity = allocated capacity.

Time-phased production rates in the Optimize Production Changeover process The OPC process considers time-phased production rates while loading the resource loads of a production family.

Example 3: ProductionStep details:

| Item   | Loc   | ProductionMethod   |   Step | Eff        |   ProdRate | ProdFamily   |
|--------|-------|--------------------|--------|------------|------------|--------------|
| X      | Y     | PM1                |      1 | 1/1//201 0 |         50 | PF1          |

| Item   | Loc   | ProductionMethod   |   Step | Eff      |   ProdRate | ProdFamily   |
|--------|-------|--------------------|--------|----------|------------|--------------|
| X      | Y     | PM11               |      1 | 2/1/2010 |         80 | PF1          |
| X      | Y     | PM1                |      1 | 3/1/2010 |         75 | PF1          |

