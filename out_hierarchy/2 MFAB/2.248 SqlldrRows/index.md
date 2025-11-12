## 2.248 SqlldrRows

This property improves the performance of publishing plan output to the DB. The property corresponds to ROWS parameter of Sqlldr. The default value of 0 corresponds to Sqlldr default value of 64 for ROWS.

Note : For best performance, this parameter can be set to a higher value. Setting it to a higher value increases the memory consumption.

Default value

0

Used by

Generate Master Plan (LP and MAP) process

DisableESPExportsSw

This property is used to disable the exporting to flat-files and writing the records to any DB tables.

Default value

0

Used by

Generate Master Plan (LP and MAP) process

NetworkPruningSw

This property is used to enable or disable Network Pruning for LPOpt datasets. When this property is set to TRUE, it will identify and remove inactive portions from the LPOpt Network before planning. This helps to reduce the LPOpt Run time and memory requirements for datasets that have a lot of inactive data (portions without demand, safety stock, inventory etc).

Default value

FALSE

Used by

Generate Master Plan (LP) process

