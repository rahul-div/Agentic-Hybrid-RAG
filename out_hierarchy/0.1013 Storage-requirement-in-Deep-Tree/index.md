## 0.1013 Storage requirement in Deep Tree

This feature provides visibility on the required storage space to plan the storage capacity (inhouse or lease) for a location ahead in time. To model multiple storage constraints for a location, the location is divided into parts. Each part is associated with a resource for storing an item or a group of items. In Deep Tree, storage is considered as a resource to display the space or capacity in a recommended plan.

To define storage constraints:

1. Define a resource with type as 9 (storage resource).
2. In the StorageRequirement:Res column for an item and a location combination, enter the defined storage resource name.

Note : For the StorageRequirement:Loc and StorageRequirement:Item combination, only one resource must be defined in the StorageRequirement:Res column.

3. Define a storage resource in the Res table:

- l Enter a location for which the storage constraint is defined in Res:Loc.
- l Enter an unique resource name in the Resource table for the combination of Res:Loc and Res:Res.
- l Enter 1 or 2, in Res:StorageClass to determine whether the storage capacity should be modeled based on the volume (1) or number of pallets (2).
4. Define a storage calendar (Cal:Type is 14) in the Cal table. Enter the calendar name in Res:Cal to associate the storage calendar with the resource.

