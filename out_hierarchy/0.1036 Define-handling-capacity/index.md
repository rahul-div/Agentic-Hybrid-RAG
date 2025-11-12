## 0.1036 Define handling capacity

In a distribution operation, the handling capacity is defined for the following:

- l Out-handling resource : Handles the shipment shipped out of a source
- l In-handling resource : Handles the shipment received at a destination
- l InOuthandling resource : Handles both the shipments received and the shipments that are shipped out of a source. This option is applicable for LPOpt solver only.

The handling capacity can be a hard (no overtime capacity is available) or soft constraint (overtime capacity is available at a cost). For a handling resource, in addition to the regular and overtime capacity you can specify a minimum handling utilization percentage.

Define the handling capacity for a resource (Res:Type is 7 for an in-handling resource, 8 for an outhandling resource, and 10 for an InOut Handling resource (Type 10 is applicable for LPOpt solver only)):

1. Define regular and overtime resource capacity for the handling resource.
2. Use the Network and Sourcing tables and define the distribution lane and sourcing details.
3. For an out-handling resource, enter the loading time in Network:LoadTime.
4. For an in-handling resource, enter the unloading time in Network:UnloadTime.
5. InStorageRequirement:Res, enter the handling resource's name to associate the resource with a distribution operation.
6. To identify this resource as an out-handling resource, enter the SourcingRequirement:StepNum value as 1 or to identify this resource as an in-handling resource, enter the SourcingRequirement:StepNum value as 3 .

Note : A resource cannot be used for both out-handling and in-handling except for LPOpt solver where InOut Handling is supported.

7. To identify a resource as an Inout-handling resource, enter the SourcingRequirement:StepNum value as 1 for out-handling and 3 for InHandling. Both these StepNum values are required for InOut Handling resource.

You can define in-handling capacity, out-handling capacity, and transportation capacity for a distribution operation. You can define different handling constraints for the different items that use a distribution

lane. In this case, the handling capacity of the handling resource does not vary for the different items but the SourcingRequirement:Rate can vary. When an item is sourced through different transportation modes, the out-handling capacity of the resource is a fixed value irrespective of the transportation mode. The rate at which the item is handled (SourcingRequirement:Rate) can vary depending on the transportation mode.

