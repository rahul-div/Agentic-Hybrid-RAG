## 0.810 SPARQ

The following parameters are supported at SKU level.

- l SKUDemandParam:UnitPrice : This field is used to model the demand price at the SKU level. The CustOrder level price is not supported by SPARQ.
- l SKUDemandParam:PriceCal : This field is used to model time varying demand price for the SKU as defined in the Cal, CalPattern and CalAttribute tables. An attribute of 44 needs to be used for Calendar Type 22.
- l SKUDemandParam:UnitCarCost : This field is used to model inventory carrying cost

- l SKUPlanningParam:FlexibleSw : By default, Supply Constraint in SPARQ is reported at the most upstream SKU. To report supply constraint at a downstream SKU, this field must be set to true. The algorithm treats this as a flexible SKU and creates NOH during the constraint generation process.

This is used in conjunction with the Lateness Based Rootcause that is enabled by turning on the LATENESS\_BASED\_RC flag in the SRE\_NODE\_CONFIG\_PROPS.

- l SKUPlanningParam:UseWIPSw : This field is used to enable multi level WIP Sweep from the alternate for a SKU. If this field is set to true, then SPARQ consumes WIP one level upstream on all the alternate paths before doing fresh production on the primary path.
- l SKUPlanningParam:InhandlingCost : This field is used to model the cost of inhandling at the destination SKU for all PlanArrivs. The cost will be reported on the destination SKU.
- l SKUPlanningParam:OuthandlingCost : This field is used to model the cost of outhandling at the source SKU for all PlanArrivs. The cost will be reported on the source SKU.
- l SKUPlanningParam:SuppInvCal : This field is used to model the time varying supply capacity calendar as defined in the Cal, CalPattern, and CalAttribute tables. An attribute of 27 for material based supply can be modeled for the SKU using the calendar type 18.
- l InfiniteSupplySw : When you set this field to 1 for a SKU then those SKUs are considered as Infinite Supply so SPARQ does not look for any supply upstream of this SKU even if they have a supply method.
- l StorableSw : When you set this field to 0 for a SKU then the SKUs are considered as non storable in SPARQ and hence the inventory accumulated is pushed to the downstream SKUs. This is enabled by enabling NOCARRY\_CLEANUP\_LIMITED flag in the SRE\_NODE\_CONFIG\_PROPS. The limitations are as follows:
- o The supply pegged to downstream demand (EOH) will only be pushed to the downstream SKU.
- o The supply which is unpegged till the end of the horizon (EOHAE) will not be pushed to the downstream SKU despite the flag being marked as 0.
- o If the Supply Method downstream of this SKU has Resource Constraints or is lot sized then this functionality will be disabled.
- o If the SKU has been modeled with any Produce Yield Calendars then the functionality will be disabled.
- o If the SKU is part of a BOM in the manufacturing process then the functionality will be disabled.
- o Multilevel push is not Supported so the excess created at a downstream level due to the push from an upstream level will not be cleaned up.

This function is ideal for the excess push down of a non-lotsized and unconstrained distribution supply chain from the Plant to RDC or DC.

- l TargetEarlySw : Used to indicate that Ask on Plan Date functionality is to be enabled on this SKU. This switch should be enabled along with the TargetEarlyDur on the Demand tables.

If the switch is enabled, a demand that is planned using the SKU will be built using earlier capacity than JIT if its possible to build at an earlier time. The planning of the SKU will be done as early as possible limited by the Minimum of Build Ahead Limit and Target Early Dur defined on the demand.

- l TargetEarlyDur : This is used for Ask on Plan Date functionality for the Forecast if it is not defined in FcstOrder or SKUDmdGroupParam. The Target Early Dur will be applicable to all the Forecasts for the SKU.
- l IndDmdUnitCost : This is used to calculate the total cost of excess measure in the Material Workbench. It is evaluated as a product of this field and the total excess left at the end of the planning.
- l UnitCarCost : Unit carrying cost for inventory. Inventory Cost measure in the Material Workbench = EOH * UNITCARCOST.

