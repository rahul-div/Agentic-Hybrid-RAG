## 2.139 Define mapping

Once mapping is defined in CUSTCOLEXPORTMAP and the Generate Master Plan (LPOpt/MAP) process is run, the customer column information is available only in the corresponding .ctl and .dat export files, not in the database tables.

CUSTCOLEXPORTMAP table contains the customer column and export table mapping to support UDCs and UDFs export.

This table has the following columns that must be defined to export the customer column information to ESP output tables.

- l CUSTCOL refers to customer column. The following are the supported CUSTCOL values:
- o User-defined columns that are defined in SCPO tables through Data Model Manager
- o User-defined fields that are defined on models through native SCP template\_meta\_ model.dat / custom\_meta\_model.dat file.
- l SOURCE MODEL is the logical model on which the customer column is modelled.
- o CUSTCOL that is defined through SCPO need to look up the SCPOTABLE for SOURCE MODEL.
- o CUSTCOL that is defined through SCP need to look up the SCPO MODEL for SOURCE MODEL.

Note : Source models such as SKU/RES PLAN or SCHEDSUPPLIES cannot be modelled for CUSTCOL that is defined through SCPO.

- l EXPORT TABLE is the ESP output table on which the customer column information is available.

