## 0.1405 Model costs and price for Reporting in Agile Workbenches

SPARQ

All Supply Chain costs &amp; revenue detailed and aggregated, are reported in Agile Workbenches. Database Modeling to enable Cost Reporting

| Cost                                                       | Database field                                                       |
|------------------------------------------------------------|----------------------------------------------------------------------|
| Unit price for SKU                                         | SKUDemandParam:UnitPrice                                             |
| Inventory Carrying Cost per Unit per Day                   | SKUDemandParam:UnitCarCost                                           |
| Resource Cost per Unit of Resource Usage                   | CalAttribute:Value for CalAttribute:Attribute = 10 and Cal:Type = 10 |
| Purchase Operation Cost per Unit of Purchase               | PurchMethod:PurchCost                                                |
| Production Operation Cost per Unit of Unyielded Production | ProductionMethod:PurchCost                                           |
| InHandling Cost per Unit of Arrival                        | SKUPlanningParam:InhandlingCost for destination SKU                  |
| Sourcing Operation Cost per Unit of Transport              | Sourcing:SourcingCost                                                |
| OutHandling Cost per Unit of Dispatches                    | SKUPlanningParam:OuthandlingCost for source SKU                      |
| Purchase Expedite Cost per Unit of Expedited Qty           | PurchMethod:ExpediteCost                                             |
| Sourcing Expedite Cost per Unit of Expedited Qty           | Sourcing:ExpediteCost                                                |
| Production Expedite Cost per Unit of Expedited Qty         | ProductionMethod:ExpediteCost                                        |

