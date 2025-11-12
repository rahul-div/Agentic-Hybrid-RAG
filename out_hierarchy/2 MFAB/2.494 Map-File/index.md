## 2.494 Map File

The option value specifies the name of the special solution file to be created for import through MAP. The solution file is the main input for MAP in the LPOpt-MAP cleanup workflow. The solution file contains the pegging information for the operation plans to the various demands or safety stock requirements. The main fields in each line of this file are:

- l Operation name
- l SKUs which the operations produce
- l Quantity to be produced
- l Operation plan start date and time

- l Operation plan end date and time
- l LP rank of the request for which this producer is being suggested (the actual pegging)

Default:

map\_input.dat

