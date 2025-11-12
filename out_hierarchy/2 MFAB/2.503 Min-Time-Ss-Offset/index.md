## 2.503 Min Time Ss Offset

Time based safety stock requirements can result in unintended planning results, in the initial buckets of the planning horizon. For example, demand can be shorted or backlogged to hold material for at least a specified minimum time before shipping it downstream.

If the option is set to True , for every SKU that has time based safety stock requirements, safety stock violation variables created only after an offset from the Plan Start Date. The offset is the maximum of the Manufacturing Lead Time or Days of Coverage value.

Default:

False

