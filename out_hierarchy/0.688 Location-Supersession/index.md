## 0.688 Location Supersession

This feature is used to cross transfer the inventory between the locations to satisfy all the demands of the locations which have InvTransferSW=1 in DynDepSrc table and inventory is available at any of the locations that are part of DynDepSrc table.

If inventory is available in more than one location in location group, supply transfer occurs based on DynDepSrc:Priority value of the sourcing. This transfer is applicable to all the demands (that is Independent, Dependent and Distribution demands) and is populated in ProxyPlanArriv table.

Cross transfer using Location supersession takes place until first Replenishment.

Inventory transfer will be done in following two ways:

- l Cross transfer (Location Supersession) without RecShips delay
- l Cross transfer RecShips with delay

A property Masterplanning.DeepTree.CreateRecShipForProxyPlanArrival is added in SRE\_NODE\_ CONFIG\_PROPS. This property describes whether to create RecShips for the Proxy Planned Arrivals or not. If this value is set to TRUE , RecShips will be created for the Proxy Planned Arrivals. If this property is set to FALSE , RecShips will not be created for the Proxy Planned Arrivals. Default value is TRUE .

When the property is false, RechShips are not created based on Proxy Planned Arrivals and delayed based on the new replenishment. There is a possibility that Recships created are less than PlanShip as PlanShip consumes ProxyPlanArriv but Recship did not consume.

This feature respects SKUDEPLOYMENTPARAM:RecShipPushOpt and SKUDEPLOYMENTPARAM:PushOpt

