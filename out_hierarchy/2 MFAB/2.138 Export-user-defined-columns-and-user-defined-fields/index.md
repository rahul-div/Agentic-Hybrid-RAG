## 2.138 Export user-defined columns and user-defined fields

Customer columns can be exported to ESP output tables. Through this modelling, both SCPO userdefined columns and SCP user-defined fields can be exported to ESP output tables.

Pre-requisites

To enable UDCs and UDFs export, the following are the prerequisites:

- l For Generate Master Plan process, set SRE\_NODE\_CONFIG\_PROPS:EnableUDCSw =1.
- l Ensure you set UDCNameWildcardFilter properly for UDCs defined through SCPO.
- l Define mappings in CUSTCOLEXPORTMAP for required customer columns.

