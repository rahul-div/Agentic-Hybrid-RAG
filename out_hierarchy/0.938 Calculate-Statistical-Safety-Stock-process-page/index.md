## 0.938 Calculate Statistical Safety Stock process page

Use this page to set options for, and to run, the Calculate Statistical Safety Stock process. The Calculate Statistical Safety Stock process allows you to run various inventory management calculations separately or together according to your business needs. For example, being able to run Average Demand, Demand Variance and SKU MSE calculations separately, allows you the option of importing externally computed Average Demand, and then calculating SKU MSE and Demand Variance using the Calculate Statistical Safety Stock process.

Note : To run this process, you must have appropriate permissions.

When you run the Calculate SKUMSE process, the system maps the DFU-level mean squared errors (DFU:StatMSE) into the SKU through the DFUtoSKU table. These values are stored in the MSE column of the SKU table. The process then smooths the SKU:MSE value with residual forecast errors (mapped from DFU:NetFcstError). If your system does not include the Demand application, then you must import values into the MSE column of the SKU table.

Note : Before you import values into the MSE column of the SKU table, ensure that the system administrator uses Data Model Manager to edit the attributes of the column.

