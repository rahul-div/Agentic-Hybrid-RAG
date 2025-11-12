## 2.637 Run the Generate Configure To Order Data process

The Configure-To-Order (CTO) manufacturing model enables manufacturing of configurations that are not defined but requested by customers, based on exact needs. The manufacturing model provides the flexibility to handle the high level of customization and configuration that is common to the computing industry. You configure an end item by selecting a set of options. In ESP, a customer order can specify how to configure a product. The custom demands have custom BOMs associated with them. A configuration is manufactured only after a firm order is placed, and the customer specifies a configuration.

To create input data for a CTO item, the following are considered:

- l Base SKU details
- l CTO order details (from the CTOCustOrder table)
- l CTO BOM details (from the CTOBOM, CTOAltBOM, and BOM tables)
- l CTO related transaction data (if there are work in progress quantities). This information is obtained from the SchedRcpts, VehicleLoadLine, and Inventory tables.

The BOM for a CTO product can contain items from the base BOM (non-configurable subordinates) and items from the CTO BOM (configurable subordinates). More than one CTO order can ask for a specific configuration (BOM). For all these orders the CTO item created is the same.

