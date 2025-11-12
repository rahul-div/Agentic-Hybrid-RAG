## 0.1012 Define storage capacity

The locations in a supply chain can be constrained by the available storage space. In certain scenarios, additional storage requirements are outsourced for a cost. Such storage requirements are modeled in terms of a regular or surplus storage capacity available at a regular or surplus storage cost. To facilitate modeling multiple storage constraints for a location, the location is apportioned into parts and each part is associated with a resource for storing a specific item or group of items.

To define storage constraints, perform the following:

1. Group items together and enter the group name in the Item:StorageGroup column.

Note : The packing details (volume or units per pallet) of the items grouped must be mentioned in Item:Vol and Item:UnitsPerPallet.

2. Define a storage calendar (Cal:Type is 14) in the Cal table. For this calendar, define a pattern in the CalPattern table and enter the following in the CalAttribute:Attribute column:
2. l StorageUnits: In CalAttribute:Value, specify the number of storage units available for regular use.
3. l StorageSurplusUnits: In CalAttribute:Value, specify the number of storage units available at a cost, if there is a requirement for surplus storage.
4. l StorageCost: In CalAttribute:Value, specify the regular storage cost.
5. l StorageSurplusCost: In CalAttribute:Value, specify the cost of using the surplus storage.

Note : The StorageUnits and StorageSurplusUnits values are either in terms of volume or number of pallets, based on Res:StorageClass of the resource for which the storage calendar is defined.

3. For the item group, define a storage resource in the Res table as follows:
- a. Enter the item group name (Item:StorageGroup) in Res:StorageGroup.
- b. Enter the location for which the storage constraint is defined in Res:Loc.
- c. Enter the resource name in Res:Res. For a Res:Loc and Res:StorageGroup combination, the Res:Res value must be unique.
- d. Enter whether the storage capacity must be modeled in terms of volume or number of pallets, in Res:StorageClass. If Res:StorageClass is 1, the storage capacity is modeled in volume. If Res:StorageClass is 2, the storage capacity is modeled in number of pallets.
- e. Enter the calendar name of the calendar defined in step 2 in Res:Cal to associate the storage calendar with the resource.
4. Enter the name of the storage resource defined, in the StorageRequirement:Res column, for an item and location combination.

Note : For a StorageRequirement:Loc and StorageRequirement:Item combination only one resource must be defined in the StorageRequirement:Res column.

