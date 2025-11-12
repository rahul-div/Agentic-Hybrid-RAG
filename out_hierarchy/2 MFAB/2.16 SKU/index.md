## 2.16 SKU

While the segmentation functionality at the SKU Demand Group level, meant for independent demand nodes (demand groups), helps you to segment raw demand (or historical sales, and so on) at its origin points, SKU segmentation allows you to segment intermediate nodes that view a dependent demand. For example, a CDC might be feeding 10 Regional Distribution Centers (RDCs), which in turn feeds 200 channels. Here, the SKU Demand Group segmentation functionality segments the 200 demand groups, while the SKU segmentation functionality segments the SKUs and SKU Demand groups of the 10 RDCs and the CDC.

The SKU segmentation functionality helps you to identify intermediate nodes that you want to treat differently. For example, the performance of a CDC that supports a lot of RDCs and demand groups (a huge dependent demand) might be more critical than a CDC supporting relatively small dependent demands. Also, a component or a raw material that has high supply risk or high demand (because it is used in a lot of finished goods) is treated differently.

The segmentation supports number and string data type attributes. All attributes required for segmentation must be specified at the deployment time.

