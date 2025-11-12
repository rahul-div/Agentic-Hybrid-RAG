## 2.200 ExportThreadsCount

Specifies the number of threads to be used for parallel export processing. For all output tables, the output records are split into sets based on the ExportThreadsCount value and the sets are exported in parallel. For example, if the ExportThreadsCount value is 2 and there are 100 records to be exported into the PlanOrder table, the 100 records are split into two sets, based on the connected SKUs, and both sets are exported in parallel.

