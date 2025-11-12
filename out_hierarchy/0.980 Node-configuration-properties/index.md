## 0.980 Node configuration properties

The Dynamic Safety Stock process can be customized using the process properties specified in the SRE\_ NODE\_CONFIG\_PROPS table in the Foundation schema. For more information, see "Add node configuration" in the Platform Installation/Administration Guide .

You can create multiple properties and assign different property values for each node configuration. The node configuration can be selected when the process is implemented, and the properties specified for the node configuration are applied during the process run.

The node configuration properties for this process are as follows:

Note : The limits are applicable only for the ROP-ROQ policy, and not for the Base policy.

| Property name     | Description                                                                                                                                                                                                                                                                                                                                                   |
|-------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| NBCoeffVarLimit   | Coefficient of variance limit for switching from negative binomial to normal distribution at the upstream node or intermediate node depending on the value of lead time demand, lead time demand standard deviation, and ROQ when calculating the safety stock targets with Luminate Demand Edge demand predictions. Data type: INTEGER Default Value: 0.40   |
| NBLTDmdLowerLimit | Minimum value of lead time demand for switching from negative binomial to normal distribution at the upstream node or intermediate node depending on the value of lead time demand, lead time demand standard deviation, and ROQ when calculating the safety stock targets with Luminate Demand Edge demand predictions. Data type: INTEGER Default Value: 80 |
| NBLTDmdUpperLimit | Maximum value of lead time demand for switching from negative binomial to normal distribution at the upstream node or intermediate node, depending on the value of lead time demand, lead time demand standard deviation, and ROQ when calculating the safety stock targets with Luminate Demand Edge demand predictions.                                     |

| Property name   | Description                                                                                                                                                                                                                                                      |
|-----------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
|                 | Note : When the SKU.FcstSource is set to 2 and the NBLTDmdUpperLimit is set to -1, Normal Distribution or Poisson distribution is considered instead of Negative Binomial for calculating the safety stock targets with Luminate Demand Edge demand predictions. |
|                 | Data type: INTEGER Default Value: 200                                                                                                                                                                                                                            |

