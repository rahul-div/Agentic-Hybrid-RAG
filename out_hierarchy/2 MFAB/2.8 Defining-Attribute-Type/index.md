## 2.8 Defining Attribute Type

The Attribute Type is defined in AttribMaster table. This determines the attribute matching if Attribute or Attribute Value is not defined for a Demand. The supported types are REGULAR and ALLOCATION.

- l REGULAR : If attribute or value is not defined for a demand, even if supply lot has the attribute and value defined, application will match the lot and use the supply to satisfy the demand.
- l ALLOCATION : If attribute or value is not defined for a demand, if supply lot has the attribute and value defined, application will not match the lot to use the supply to satisfy the demand. This attribute is used to allocate certain supply to certain types of demands. If you define this attribute, the supply cannot allocated to any demand without that attribute.

