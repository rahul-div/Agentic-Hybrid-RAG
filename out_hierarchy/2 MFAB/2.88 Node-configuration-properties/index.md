## 2.88 Node configuration properties

The Segmentation Workbench can be customized using the process properties specified in the SRE\_ NODE\_CONFIG\_PROPS table in the Foundation schema. For more information, see "Add node configuration" in the Platform Installation/Administration Guide .

You can create multiple properties and assign different property values for each node configuration. The node configuration can be selected when the workbench is implemented.

The node configuration properties are as follows:

| Property name                     | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
|-----------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Segmentation.SkipSegResultCalcVal | Determines whether to calculate the values of SKUs or SKU Demand Groups when exporting from the Review Output page of Segmentation Workbench. The values are calculated for the attributes selected in the Pre-defined attributes window of the Attributes page. If the value is set to true , the SKU or SKU Demand Group values are not calculated when exporting from the Review Output page. If the value is set to false , the SKU or SKU Demand Group values are calculated when exporting from the Review Output page. l Data type: BOOLEAN l Default value: True |

Vendor

