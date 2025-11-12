## 2.639 Generate Configure To Order Data process page

The CTO process can be run in one of the modes (Add or Delete) based on search. The search created for this process considers  CTOCustOrder, Item, Loc, and SKU with any of the columns as primary table. Generally, search is Item-specific or OrderId-specific.

- l Delete mode : Delete all CTO related data based on the search selected as input and purge corresponding data from the input, output, and transaction tables.

Note : When the CTO input data is loaded into the application, all CTO items that are created are updated in the  CTOItemLog table. This table is used during the Delete mode.

- l Add mode : Based on search selection it will load CTO related data by reading values from the CTOCustOrder,  CTOBOM,  CTOAltBOM and BOM tables.

