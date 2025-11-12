## 0.1404 Define a storage cost

To define the cost of using a storage resource (Res: Type is 9), do the following:

1. Define a storage calendar (Cal: Type is 14) in the Cal table.
2. Define a pattern for this calendar in the CalPattern table.
3. For this calendar, define the following attributes in the CalAttribute:Attribute field:
4. l StorageUnits: In CalAttribute:Value, specify the number of storage units available for regular use.
5. l StorageSurplusUnits: In CalAttribute: Value, specify the number of storage units available at a cost, if there is a requirement for surplus storage.
6. l StorageCost: In CalAttribute: Value, specify the regular storage cost.
7. l StorageSurplusCost: In CalAttribute: Value, specify the cost of using the surplus storage.
4. Associate this calendar to a resource by specifying this calendar name in the Res:Cal field.

