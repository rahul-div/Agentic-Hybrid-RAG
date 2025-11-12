## 0.1157 Notes :

- l When you run the Generate Forecast Orders process to populate the forecast orders from the DFUToSKUFcst table into the FcstOrder table, the FcstOrder:DmdGroup column is not populated. You can enter the customer or customer group name in the FcstOrder:DmdGroup column.
- l Netted forecast orders that originate from forecast netting engines other than SCPO forecast netting, may have demand groups associated with them. You can perform the following:
- o Import these forecast orders into the SKUExternalFcst and FcstOrder tables along with the demand groups.

Or

Import the forecast orders and enter the demand group names in the FcstOrder:DmdGroup column.

- o Prioritize these forecast orders based on the demand groups.
- l You can use the Flexible Editor, to edit the values in the FcstOrder table. For more information, see Work with Flexible Editor pages.

After planning, when the pegging information is exported into the IndDmdLink and OrderLink tables, the customer or customer group name is exported into the following columns:

- l IndDmdLink:Cust and OrderLink:Cust (for customer orders)
- l IndDmdLink:DmdGroup and OrderLink:DmdGroup (for forecast orders)

