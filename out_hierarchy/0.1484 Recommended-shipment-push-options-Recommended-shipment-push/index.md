## 0.1484 Recommended shipment push options (Recommended shipment push options)

This enhancement ensures that the supply quantity from source is pushed to the destination location whenever the,

- l Supply is available (PlanArrival:AvailDate)
- l Supply quantity is more than the minimum lot size for an available supply

Moreover, even the left over non-lot sized quantities at the source location are also pushed to the destination location, irrespective of a plan ship demand.

The options 2 and 3 are updated and 4 and 5 are added in the SKUDeploymentParam:RecShipPushOpt column. The description of these options is as follows:

