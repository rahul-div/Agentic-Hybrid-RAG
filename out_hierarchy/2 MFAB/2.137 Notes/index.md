## 2.137 Notes :

- l A UDC name can be a combination of alphabetic characters, numerals, and underscore. It should start with U\_ESP , to identify it as a column defined for ESP.
- l You can use the property in the SRE\_NODE\_CONFIG\_PROPS table to specify if the UDCs defined must be imported into the planning engine.
- l You can use the property in the SRE\_NODE\_CONFIG\_PROPS table to identify the UDCs that must be imported into the planning engine.
- l If a UDC by the same name exists in CalPattern and CalAttribute, the UDC in CalAttribute is imported into the planning engine.
- l If a UDC by the same name exists in Network and Sourcing, the UDC in Sourcing is imported into the planning engine.
- l If a UDC by the same name exists in VehicleLoad and VehicleLoadLine, the UDC in VehicleLoadLine is imported into the planning engine.
- l If a UDC by the same name exists in SchedRcpts and SchedRcptsDetail, the UDC in SchedRcptsDetail is imported into the planning engine.
- l After the Generate Master Plan process is run, the UDCs are not exported into any of the output tables.

For information on how to add UDCs using the Data Model Manager, see "Create a user-defined column" in the Platform Administration Guide .

