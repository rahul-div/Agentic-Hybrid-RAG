## 0.699 Set up demand parameters

Set the SupersedeSw column in the following tables to specify the mappings of demand data that can be superseded.

| Table                | Description                                                                                                          | Populated by   | Input or Output   |
|----------------------|----------------------------------------------------------------------------------------------------------------------|----------------|-------------------|
| DFUToSKU:SupersedeSw | Switch that identifies the mappings of demand data from a DFU to a SKU that can be superseded and those that cannot. | User           | Input             |

04/02/2021

300

04/04/2021

300|

04/05/2021|

04/06/2021|

04/08/2021

04/10/2021

04/11/2021

300|

04/12/2021

300|

04/13/2021

300|

| Table                    | Description                                                                                                                               | Populated by                           | Input or Output   |
|--------------------------|-------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------|-------------------|
| DFUToSKUFcst:SupersedeSw | Switch that identifies the forecast demands that have been mapped to a SKU from a DFU that can be superseded and the demands that cannot. | System (but can be edited by the user) | Input             |

Set the SupersedeSw column in the following tables to specify the demands that are supersedable and those that are not.

| Table                        | Description                                                                                                                                                                     | Populated by   | Input or Output   |
|------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------|-------------------|
| DepDmdStatic:SupersedeSw     | Switch indicates the demand placed on a subordinate SKU by a parent SKU that can be superseded. This value is set to Y only if the corresponding value of BOM:SupersedeSw is Y. | System         | Input             |
| SKUExternalFcst :SupersedeSw | Switch indicates the external forecast demand that can be superseded.                                                                                                           | User           | Input             |
| CustOrder:SupersedeSw        | Switch indicates the customer order demand that can be superseded.                                                                                                              | User           | Input             |

If you are working with subordinate SKUs, set the following switch to identify which demands can be superseded:

| Table           | Description                                                                                                               | Populated by   | Input or Output   |
|-----------------|---------------------------------------------------------------------------------------------------------------------------|----------------|-------------------|
| BOM:SupersedeSw | Switch identifies the demands placed on a subordinate SKU (BOM:Subord) by a parent SKU (BOM:Item) that can be superseded. | User           | Input             |

